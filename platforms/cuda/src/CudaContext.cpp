/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2009-2025 Stanford University and the Authors.      *
 * Authors: Peter Eastman                                                     *
 * Contributors:                                                              *
 *                                                                            *
 * This program is free software: you can redistribute it and/or modify       *
 * it under the terms of the GNU Lesser General Public License as published   *
 * by the Free Software Foundation, either version 3 of the License, or       *
 * (at your option) any later version.                                        *
 *                                                                            *
 * This program is distributed in the hope that it will be useful,            *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of             *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              *
 * GNU Lesser General Public License for more details.                        *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public License   *
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.      *
 * -------------------------------------------------------------------------- */

#ifdef WIN32
  #define _USE_MATH_DEFINES // Needed to get M_PI
#endif
#include <cmath>
#include "CudaContext.h"
#include "CudaArray.h"
#include "CudaBondedUtilities.h"
#include "CudaEvent.h"
#include "CudaFFT3D.h"
#include "CudaIntegrationUtilities.h"
#include "CudaKernels.h"
#include "CudaKernelSources.h"
#include "CudaNonbondedUtilities.h"
#include "CudaProgram.h"
#include "CudaSort.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ContextSelector.h"
#include "SHA1.h"
#include "openmm/MonteCarloFlexibleBarostat.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/VirtualSite.h"
#include "CudaExpressionUtilities.h"
#include "openmm/internal/ContextImpl.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <typeinfo>
#include <sys/stat.h>
#include <cudaProfiler.h>
#include <nvrtc.h>
#ifndef WIN32
  #include <unistd.h>
#endif


#define CHECK_RESULT(result) CHECK_RESULT2(result, errorMessage);
#define CHECK_RESULT2(result, prefix) \
    if (result != CUDA_SUCCESS) { \
        std::stringstream m; \
        m<<prefix<<": "<<getErrorString(result)<<" ("<<result<<")"<<" at "<<__FILE__<<":"<<__LINE__; \
        throw OpenMMException(m.str());\
    }
#define CHECK_NVRTC_RESULT(result, prefix) \
    if (result != NVRTC_SUCCESS) { \
        stringstream m; \
        m<<prefix<<": "<<nvrtcGetErrorString(result)<<" ("<<result<<")"<<" at "<<__FILE__<<":"<<__LINE__; \
        throw OpenMMException(m.str());\
    }

using namespace OpenMM;
using namespace std;

const int CudaContext::ThreadBlockSize = 64;
const int CudaContext::TileSize = sizeof(tileflags)*8;
bool CudaContext::hasInitializedCuda = false;

CudaContext::CudaContext(const System& system, int deviceIndex, bool useBlockingSync, const string& precision, const string& tempDir, CudaPlatform::PlatformData& platformData,
        CudaContext* originalContext) : ComputeContext(system), platformData(platformData), contextIsValid(false), hasAssignedPosqCharges(false),
        pinnedBuffer(NULL), integration(NULL), expression(NULL), bonded(NULL), nonbonded(NULL), useBlockingSync(useBlockingSync),
        gpuReorderInitialized(false), hasNonZeroCellOffsets(false),
        stepGraphExec(NULL), stepGraphExec3(NULL), stepGraphExec4(NULL), stepGraphExec8(NULL), stepGraphExec12(NULL), stepGraphExec24(NULL),
        stepGraphCapturing(false), stepGraphDisabled(false), stepGraphInvalidated(true), stepGraphBoxIndependent(false), stepGraphForceGroups(0),
        forceEnergyGraphExec(NULL), feGraphCapturing(false), feGraphDisabled(false), feGraphInvalidated(true), feGraphBoxIndependent(false), feGraphSkipsMerge(false), feGraphForceGroups(0),
        feHostC0(0.0), feHostC1(0.0), pinnedEnergySum0(NULL), pinnedEnergySum1(NULL), pinnedBarostatCount0(NULL), pinnedBarostatCount1(NULL),
        asyncBarostatSlot(0),
        pinnedDeviceBox(NULL), pinnedDeviceBoxDouble(NULL), pinnedDeviceBoxSlot(0), useDeviceBox(false), hostBoxDirty(false), hostBoxVersion(0), useFastForce(false), longForceExternallyUsed(false), forcesCleanForStepGraph(false), stepGraphSkipsForceClear(false), hasZeroMassAtom(false), pmeDirectForceClaimCount(0), cmRemoverCount(0), cmInvTotalMass(0.0) {
    pinnedAsyncBarostatCounts[0] = pinnedAsyncBarostatCounts[1] = NULL;
    asyncBarostatCountEvent[0] = asyncBarostatCountEvent[1] = NULL;
    asyncBarostatCountPending[0] = asyncBarostatCountPending[1] = false;
    graphBoxVecX = make_double4(0, 0, 0, 0);
    graphBoxVecY = make_double4(0, 0, 0, 0);
    graphBoxVecZ = make_double4(0, 0, 0, 0);
    int cudaDriverVersion;
    cuDriverGetVersion(&cudaDriverVersion);
    if (!hasInitializedCuda) {
        CHECK_RESULT2(cuInit(0), "Error initializing CUDA");
        hasInitializedCuda = true;
    }
    if (precision == "single") {
        useDoublePrecision = false;
        useMixedPrecision = false;
    }
    else if (precision == "mixed") {
        useDoublePrecision = false;
        useMixedPrecision = true;
    }
    else if (precision == "double") {
        useDoublePrecision = true;
        useMixedPrecision = false;
    }
    else
        throw OpenMMException("Illegal value for Precision: "+precision);
    char* cacheVariable = getenv("OPENMM_CACHE_DIR");
    cacheDir = (cacheVariable == NULL ? tempDir : string(cacheVariable));
#ifdef WIN32
    this->tempDir = tempDir+"\\";
    cacheDir = cacheDir+"\\";
#else
    this->tempDir = tempDir+"/";
    cacheDir = cacheDir+"/";
#endif
    contextIndex = platformData.contexts.size();
    string errorMessage = "Error initializing Context";
    if (originalContext == NULL) {
        isLinkedContext = false;
        int numDevices;
        CHECK_RESULT(cuDeviceGetCount(&numDevices));
        if (deviceIndex < -1 || deviceIndex >= numDevices)
            throw OpenMMException("Illegal value for DeviceIndex: "+intToString(deviceIndex));

        vector<int> devicePrecedence;
        if (deviceIndex == -1) {
            devicePrecedence = getDevicePrecedence();
        } else {
            devicePrecedence.push_back(deviceIndex);
        }

        this->deviceIndex = -1;
        for (int i = 0; i < static_cast<int>(devicePrecedence.size()); i++) {
            int trialDeviceIndex = devicePrecedence[i];
            CHECK_RESULT(cuDeviceGet(&device, trialDeviceIndex));
            defaultOptimizationOptions = "--use_fast_math";
            unsigned int flags = CU_CTX_MAP_HOST;
            if (useBlockingSync)
                flags += CU_CTX_SCHED_BLOCKING_SYNC;
            else
                flags += CU_CTX_SCHED_SPIN;

#if CUDA_VERSION < 13000
            CUresult result = cuCtxCreate(&context, flags, device);
#else
            CUctxCreateParams params = {};
            CUresult result = cuCtxCreate(&context, &params, flags, device);
#endif
            if (result == CUDA_SUCCESS) {
                this->deviceIndex = trialDeviceIndex;
                CUcontext popped;
                cuCtxPopCurrent(&popped);
                break;
            }
        }
        if (this->deviceIndex == -1) {
            if (deviceIndex != -1)
                throw OpenMMException("The requested CUDA device could not be loaded");
            else
                throw OpenMMException("No compatible CUDA device is available");
        }
    }
    else {
        isLinkedContext = true;
        context = originalContext->context;
        this->deviceIndex = originalContext->deviceIndex;
        this->device = originalContext->device;
    }

    int major, minor;
    CHECK_RESULT(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    CHECK_RESULT(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    int numThreadBlocksPerComputeUnit = (major == 6 ? 4 : 6);
    if (cudaDriverVersion < 7000) {
        // This is a workaround to support GTX 980 with CUDA 6.5.  It reports
        // its compute capability as 5.2, but the compiler doesn't support
        // anything beyond 5.0.
        if (major == 5)
            minor = 0;
    }
    if (cudaDriverVersion < 8000) {
        // This is a workaround to support Pascal with CUDA 7.5.  It reports
        // its compute capability as 6.x, but the compiler doesn't support
        // anything beyond 5.3.
        if (major == 6) {
            major = 5;
            minor = 3;
        }
    }
    gpuArchitecture = 10*major+minor;
    computeCapability = major+0.1*minor;

    contextIsValid = true;
    ContextSelector selector(*this);
    CHECK_RESULT(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_SHARED));
    if (contextIndex > 0 && originalContext == NULL) {
        int canAccess;
        cuDeviceCanAccessPeer(&canAccess, getDevice(), platformData.contexts[0]->getDevice());
        if (canAccess) {
            {
                ContextSelector selector2(*platformData.contexts[0]);
                CHECK_RESULT(cuCtxEnablePeerAccess(getContext(), 0));
            }
            CHECK_RESULT(cuCtxEnablePeerAccess(platformData.contexts[0]->getContext(), 0));
        }
    }
    defaultQueue = shared_ptr<ComputeQueueImpl>(CudaQueue::createWithFlags(CU_STREAM_DEFAULT));
    currentQueue = defaultQueue;
    numAtoms = system.getNumParticles();
    paddedNumAtoms = TileSize*((numAtoms+TileSize-1)/TileSize);
    numAtomBlocks = (paddedNumAtoms+(TileSize-1))/TileSize;
    int multiprocessors;
    CHECK_RESULT(cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    numThreadBlocks = numThreadBlocksPerComputeUnit*multiprocessors;
    if (cudaDriverVersion >= 9000) {
        compilationDefines["SYNC_WARPS"] = "__syncwarp();";
        compilationDefines["SHFL(var, srcLane)"] = "__shfl_sync(0xffffffff, var, srcLane);";
        compilationDefines["BALLOT(var)"] = "__ballot_sync(0xffffffff, var);";
    }
    else {
        compilationDefines["SYNC_WARPS"] = "";
        compilationDefines["SHFL(var, srcLane)"] = "__shfl(var, srcLane);";
        compilationDefines["BALLOT(var)"] = "__ballot(var);";
    }
    if (useDoublePrecision) {
        posq.initialize<double4>(*this, paddedNumAtoms, "posq");
        velm.initialize<double4>(*this, paddedNumAtoms, "velm");
        compilationDefines["USE_DOUBLE_PRECISION"] = "1";
        compilationDefines["make_real2"] = "make_double2";
        compilationDefines["make_real3"] = "make_double3";
        compilationDefines["make_real4"] = "make_double4";
        compilationDefines["make_mixed2"] = "make_double2";
        compilationDefines["make_mixed3"] = "make_double3";
        compilationDefines["make_mixed4"] = "make_double4";
    }
    else if (useMixedPrecision) {
        posq.initialize<float4>(*this, paddedNumAtoms, "posq");
        posqCorrection.initialize<float4>(*this, paddedNumAtoms, "posqCorrection");
        velm.initialize<double4>(*this, paddedNumAtoms, "velm");
        compilationDefines["USE_MIXED_PRECISION"] = "1";
        compilationDefines["make_real2"] = "make_float2";
        compilationDefines["make_real3"] = "make_float3";
        compilationDefines["make_real4"] = "make_float4";
        compilationDefines["make_mixed2"] = "make_double2";
        compilationDefines["make_mixed3"] = "make_double3";
        compilationDefines["make_mixed4"] = "make_double4";
    }
    else {
        posq.initialize<float4>(*this, paddedNumAtoms, "posq");
        velm.initialize<float4>(*this, paddedNumAtoms, "velm");
        compilationDefines["make_real2"] = "make_float2";
        compilationDefines["make_real3"] = "make_float3";
        compilationDefines["make_real4"] = "make_float4";
        compilationDefines["make_mixed2"] = "make_float2";
        compilationDefines["make_mixed3"] = "make_float3";
        compilationDefines["make_mixed4"] = "make_float4";
    }
    force.initialize<long long>(*this, paddedNumAtoms*3, "force");
    posCellOffsets.resize(paddedNumAtoms, mm_int4(0, 0, 0, 0));
    posCellOffsetsDevice.initialize<int4>(*this, paddedNumAtoms, "posCellOffsets");
    atomIndexDevice.initialize<int>(*this, paddedNumAtoms, "atomIndex");
    atomIndex.resize(paddedNumAtoms);
    for (int i = 0; i < paddedNumAtoms; ++i)
        atomIndex[i] = i;
    atomIndexDevice.upload(atomIndex);

    // Create utility kernels that are used in multiple places.

    CUmodule utilities = createModule(CudaKernelSources::vectorOps+CudaKernelSources::utilities);
    clearBufferKernel = getKernel(utilities, "clearBuffer");
    clearTwoBuffersKernel = getKernel(utilities, "clearTwoBuffers");
    clearThreeBuffersKernel = getKernel(utilities, "clearThreeBuffers");
    clearFourBuffersKernel = getKernel(utilities, "clearFourBuffers");
    clearFiveBuffersKernel = getKernel(utilities, "clearFiveBuffers");
    clearSixBuffersKernel = getKernel(utilities, "clearSixBuffers");
    reduceEnergyKernel = getKernel(utilities, "reduceEnergy");
    setChargesKernel = getKernel(utilities, "setCharges");
    wrapSingleMoleculeKernel = getKernel(utilities, "wrapSingleMolecule");
    computeMoleculeBinsKernel = getKernel(utilities, "computeMoleculeBinsAndWrap");
    gatherGroupAtomsKernel = getKernel(utilities, "gatherGroupAtoms");
    scatterGroupAtomsKernel = getKernel(utilities, "scatterGroupAtoms");
    unwrapPositionsKernel = getKernel(utilities, "unwrapPositions");
    mergeFastForceKernel = getKernel(utilities, "mergeFastForce");
    setIntValueKernel = getKernel(utilities, "setIntValue");
    clearFusedCMStateKernel = getKernel(utilities, "clearFusedCMState");
    calcFusedCMVelKernel = getKernel(utilities, "calcFusedCMVel");

    // Set defines based on the requested precision.

    compilationDefines["SQRT"] = useDoublePrecision ? "sqrt" : "sqrtf";
    compilationDefines["RSQRT"] = useDoublePrecision ? "rsqrt" : "rsqrtf";
    compilationDefines["RECIP"] = useDoublePrecision ? "1.0/" : "1.0f/";
    compilationDefines["EXP"] = useDoublePrecision ? "exp" : "expf";
    compilationDefines["LOG"] = useDoublePrecision ? "log" : "logf";
    compilationDefines["POW"] = useDoublePrecision ? "pow" : "powf";
    compilationDefines["COS"] = useDoublePrecision ? "cos" : "cosf";
    compilationDefines["SIN"] = useDoublePrecision ? "sin" : "sinf";
    compilationDefines["TAN"] = useDoublePrecision ? "tan" : "tanf";
    compilationDefines["ACOS"] = useDoublePrecision ? "acos" : "acosf";
    compilationDefines["ASIN"] = useDoublePrecision ? "asin" : "asinf";
    compilationDefines["ATAN"] = useDoublePrecision ? "atan" : "atanf";
    compilationDefines["ERF"] = useDoublePrecision ? "erf" : "erff";
    compilationDefines["ERFC"] = useDoublePrecision ? "erfc" : "erfcf";
    compilationDefines["FMA"] = useDoublePrecision ? "fma" : "fmaf";

    // Set defines for applying periodic boundary conditions.

    Vec3 boxVectors[3];
    system.getDefaultPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
    boxIsTriclinic = (boxVectors[0][1] != 0.0 || boxVectors[0][2] != 0.0 ||
                      boxVectors[1][0] != 0.0 || boxVectors[1][2] != 0.0 ||
                      boxVectors[2][0] != 0.0 || boxVectors[2][1] != 0.0);
    for (int i = 0; i < system.getNumForces(); i++)
        if (dynamic_cast<const MonteCarloFlexibleBarostat*>(&system.getForce(i)) != NULL)
            boxIsTriclinic = true;
    if (boxIsTriclinic) {
        compilationDefines["APPLY_PERIODIC_TO_DELTA(delta)"] =
            "{"
            "real scale3 = floor(delta.z*invPeriodicBoxSize.z+0.5f); \\\n"
            "delta.x -= scale3*periodicBoxVecZ.x; \\\n"
            "delta.y -= scale3*periodicBoxVecZ.y; \\\n"
            "delta.z -= scale3*periodicBoxVecZ.z; \\\n"
            "real scale2 = floor(delta.y*invPeriodicBoxSize.y+0.5f); \\\n"
            "delta.x -= scale2*periodicBoxVecY.x; \\\n"
            "delta.y -= scale2*periodicBoxVecY.y; \\\n"
            "real scale1 = floor(delta.x*invPeriodicBoxSize.x+0.5f); \\\n"
            "delta.x -= scale1*periodicBoxVecX.x;}";
        compilationDefines["APPLY_PERIODIC_TO_POS(pos)"] =
            "{"
            "real scale3 = floor(pos.z*invPeriodicBoxSize.z); \\\n"
            "pos.x -= scale3*periodicBoxVecZ.x; \\\n"
            "pos.y -= scale3*periodicBoxVecZ.y; \\\n"
            "pos.z -= scale3*periodicBoxVecZ.z; \\\n"
            "real scale2 = floor(pos.y*invPeriodicBoxSize.y); \\\n"
            "pos.x -= scale2*periodicBoxVecY.x; \\\n"
            "pos.y -= scale2*periodicBoxVecY.y; \\\n"
            "real scale1 = floor(pos.x*invPeriodicBoxSize.x); \\\n"
            "pos.x -= scale1*periodicBoxVecX.x;}";
        compilationDefines["APPLY_PERIODIC_TO_POS_WITH_CENTER(pos, center)"] =
            "{"
            "real scale3 = floor((pos.z-center.z)*invPeriodicBoxSize.z+0.5f); \\\n"
            "pos.x -= scale3*periodicBoxVecZ.x; \\\n"
            "pos.y -= scale3*periodicBoxVecZ.y; \\\n"
            "pos.z -= scale3*periodicBoxVecZ.z; \\\n"
            "real scale2 = floor((pos.y-center.y)*invPeriodicBoxSize.y+0.5f); \\\n"
            "pos.x -= scale2*periodicBoxVecY.x; \\\n"
            "pos.y -= scale2*periodicBoxVecY.y; \\\n"
            "real scale1 = floor((pos.x-center.x)*invPeriodicBoxSize.x+0.5f); \\\n"
            "pos.x -= scale1*periodicBoxVecX.x;}";
    }
    else {
        compilationDefines["APPLY_PERIODIC_TO_DELTA(delta)"] =
            "{"
            "delta.x -= floor(delta.x*invPeriodicBoxSize.x+0.5f)*periodicBoxSize.x; \\\n"
            "delta.y -= floor(delta.y*invPeriodicBoxSize.y+0.5f)*periodicBoxSize.y; \\\n"
            "delta.z -= floor(delta.z*invPeriodicBoxSize.z+0.5f)*periodicBoxSize.z;}";
        compilationDefines["APPLY_PERIODIC_TO_POS(pos)"] =
            "{"
            "pos.x -= floor(pos.x*invPeriodicBoxSize.x)*periodicBoxSize.x; \\\n"
            "pos.y -= floor(pos.y*invPeriodicBoxSize.y)*periodicBoxSize.y; \\\n"
            "pos.z -= floor(pos.z*invPeriodicBoxSize.z)*periodicBoxSize.z;}";
        compilationDefines["APPLY_PERIODIC_TO_POS_WITH_CENTER(pos, center)"] =
            "{"
            "pos.x -= floor((pos.x-center.x)*invPeriodicBoxSize.x+0.5f)*periodicBoxSize.x; \\\n"
            "pos.y -= floor((pos.y-center.y)*invPeriodicBoxSize.y+0.5f)*periodicBoxSize.y; \\\n"
            "pos.z -= floor((pos.z-center.z)*invPeriodicBoxSize.z+0.5f)*periodicBoxSize.z;}";
    }

    // Create utilities objects.

    useDeviceBox = (!useDoublePrecision && !boxIsTriclinic);
    if (useDeviceBox) {
        deviceBoxFloat.initialize<float4>(*this, 8, "deviceBoxFloat");
        deviceBoxDouble.initialize<double4>(*this, 4, "deviceBoxDouble");
        CHECK_RESULT(cuMemHostAlloc((void**)&pinnedDeviceBox, 64*sizeof(float4), 0));
        CHECK_RESULT(cuMemHostAlloc((void**)&pinnedDeviceBoxDouble, 32*sizeof(double4), 0));
        pinnedDeviceBoxSlot = 0;
        setPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
    }
    useFastForce = !useDoublePrecision;
    hasZeroMassAtom = false;
    for (int i = 0; i < numAtoms; i++)
        if (system.getParticleMass(i) == 0.0) {
            hasZeroMassAtom = true;
            break;
        }
    if (useFastForce) {
        fastForce.initialize<int>(*this, 3*paddedNumAtoms, "fastForce");
        longForceDirty.initialize<int>(*this, 1, "longForceDirty");
        pmeForce.initialize<float4>(*this, paddedNumAtoms, "pmeForce");
        cmState.initialize<double4>(*this, 2, "cmState");
        clearBuffer(fastForce);
        clearBuffer(longForceDirty);
        clearBuffer(pmeForce);
        clearBuffer(cmState);
    }
    bonded = new CudaBondedUtilities(*this);
    nonbonded = new CudaNonbondedUtilities(*this);
    integration = new CudaIntegrationUtilities(*this, system);
    expression = new CudaExpressionUtilities(*this);
    clearBuffer(posq);
    clearBuffer(posCellOffsetsDevice);
    devicePosCellOffsetsDirty = false;
    hasNonZeroCellOffsets = false;
}

CudaContext::~CudaContext() {
    pushAsCurrent();
    clearGpuReorder();
    for (auto force : forces)
        delete force;
    for (auto listener : reorderListeners)
        delete listener;
    for (auto computation : preComputations)
        delete computation;
    for (auto computation : postComputations)
        delete computation;
    if (pinnedBuffer != NULL)
        cuMemFreeHost(pinnedBuffer);
    if (pinnedDeviceBox != NULL)
        cuMemFreeHost(pinnedDeviceBox);
    if (pinnedDeviceBoxDouble != NULL)
        cuMemFreeHost(pinnedDeviceBoxDouble);
    if (pinnedEnergySum0 != NULL)
        cuMemFreeHost(pinnedEnergySum0);
    if (pinnedEnergySum1 != NULL)
        cuMemFreeHost(pinnedEnergySum1);
    if (pinnedBarostatCount0 != NULL)
        cuMemFreeHost(pinnedBarostatCount0);
    if (pinnedBarostatCount1 != NULL)
        cuMemFreeHost(pinnedBarostatCount1);
    for (int s = 0; s < 2; s++) {
        if (pinnedAsyncBarostatCounts[s] != NULL)
            cuMemFreeHost(pinnedAsyncBarostatCounts[s]);
        if (asyncBarostatCountEvent[s] != NULL)
            cuEventDestroy(asyncBarostatCountEvent[s]);
    }
    if (integration != NULL)
        delete integration;
    if (expression != NULL)
        delete expression;
    if (bonded != NULL)
        delete bonded;
    if (nonbonded != NULL)
        delete nonbonded;
    if (stepGraphExec != NULL) {
        cuGraphExecDestroy(stepGraphExec);
        stepGraphExec = NULL;
    }
    if (stepGraphExec3 != NULL) {
        cuGraphExecDestroy(stepGraphExec3);
        stepGraphExec3 = NULL;
    }
    if (stepGraphExec4 != NULL) {
        cuGraphExecDestroy(stepGraphExec4);
        stepGraphExec4 = NULL;
    }
    if (stepGraphExec8 != NULL) {
        cuGraphExecDestroy(stepGraphExec8);
        stepGraphExec8 = NULL;
    }
    if (stepGraphExec12 != NULL) {
        cuGraphExecDestroy(stepGraphExec12);
        stepGraphExec12 = NULL;
    }
    if (stepGraphExec24 != NULL) {
        cuGraphExecDestroy(stepGraphExec24);
        stepGraphExec24 = NULL;
    }
    if (forceEnergyGraphExec != NULL) {
        cuGraphExecDestroy(forceEnergyGraphExec);
        forceEnergyGraphExec = NULL;
    }
    currentQueue.reset();
    defaultQueue.reset();
    if (contextIsValid && !isLinkedContext)
        cuProfilerStop();
    popAsCurrent();
    string errorMessage = "Error deleting Context";
    if (contextIsValid && !isLinkedContext)
        cuCtxDestroy(context);
    contextIsValid = false;
}

void CudaContext::initialize() {
    ContextSelector selector(*this);
    string errorMessage = "Error initializing Context";
    int numEnergyBuffers = max(numThreadBlocks*ThreadBlockSize, nonbonded->getNumEnergyBuffers());
    int multiprocessors;
    CHECK_RESULT2(cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "Error checking GPU properties");
    if (useDoublePrecision) {
        energyBuffer.initialize<double>(*this, numEnergyBuffers, "energyBuffer");
        energySum.initialize<double>(*this, multiprocessors, "energySum");
        int pinnedBufferSize = max(paddedNumAtoms*4, numEnergyBuffers);
        CHECK_RESULT(cuMemHostAlloc(&pinnedBuffer, pinnedBufferSize*sizeof(double), 0));
    }
    else if (useMixedPrecision) {
        energyBuffer.initialize<double>(*this, numEnergyBuffers, "energyBuffer");
        energySum.initialize<double>(*this, multiprocessors, "energySum");
        int pinnedBufferSize = max(paddedNumAtoms*4, numEnergyBuffers);
        CHECK_RESULT(cuMemHostAlloc(&pinnedBuffer, pinnedBufferSize*sizeof(double), 0));
    }
    else {
        energyBuffer.initialize<float>(*this, numEnergyBuffers, "energyBuffer");
        energySum.initialize<float>(*this, multiprocessors, "energySum");
        int pinnedBufferSize = max(paddedNumAtoms*6, numEnergyBuffers);
        CHECK_RESULT(cuMemHostAlloc(&pinnedBuffer, pinnedBufferSize*sizeof(float), 0));
    }
    for (int i = 0; i < numAtoms; i++) {
        double mass = system.getParticleMass(i);
        if (useDoublePrecision || useMixedPrecision)
            ((double4*) pinnedBuffer)[i] = make_double4(0.0, 0.0, 0.0, mass == 0.0 ? 0.0 : 1.0/mass);
        else
            ((float4*) pinnedBuffer)[i] = make_float4(0.0f, 0.0f, 0.0f, mass == 0.0 ? 0.0f : (float) (1.0/mass));
    }
    velm.upload(pinnedBuffer);
    bonded->initialize(system);
    addAutoclearBuffer(force.getDevicePointer(), force.getSize()*force.getElementSize());
    if (hasFastForce()) {
        addAutoclearBuffer(fastForce);
        addAutoclearBuffer(pmeForce);
    }
    int numEnergyParamDerivs = energyParamDerivNames.size();
    if (numEnergyParamDerivs > 0) {
        if (useDoublePrecision || useMixedPrecision)
            energyParamDerivBuffer.initialize<double>(*this, numEnergyParamDerivs*numEnergyBuffers, "energyParamDerivBuffer");
        else
            energyParamDerivBuffer.initialize<float>(*this, numEnergyParamDerivs*numEnergyBuffers, "energyParamDerivBuffer");
        addAutoclearBuffer(energyParamDerivBuffer);
    }
    findMoleculeGroups();
    nonbonded->initialize(system);
    CHECK_RESULT(cuMemHostAlloc(&pinnedEnergySum0, energySum.getSize()*energySum.getElementSize(), 0));
    CHECK_RESULT(cuMemHostAlloc(&pinnedEnergySum1, energySum.getSize()*energySum.getElementSize(), 0));
    CHECK_RESULT(cuMemHostAlloc((void**)&pinnedBarostatCount0, 2*sizeof(unsigned int), 0));
    CHECK_RESULT(cuMemHostAlloc((void**)&pinnedBarostatCount1, 2*sizeof(unsigned int), 0));
    for (int s = 0; s < 2; s++) {
        CHECK_RESULT(cuMemHostAlloc((void**)&pinnedAsyncBarostatCounts[s], 2*sizeof(unsigned int), 0));
        CHECK_RESULT(cuEventCreate(&asyncBarostatCountEvent[s], getEventFlags()));
    }
}

void CudaContext::initializeContexts() {
    getPlatformData().initializeContexts(system);
}

FFT3D CudaContext::createFFT(int xsize, int ysize, int zsize, bool realToComplex) {
    return FFT3D(new CudaFFT3D(*this, xsize, ysize, zsize, realToComplex));
}

void CudaContext::setAsCurrent() {
    if (contextIsValid)
        cuCtxSetCurrent(context);
}

void CudaContext::pushAsCurrent() {
    if (contextIsValid)
        cuCtxPushCurrent(context);
}

void CudaContext::popAsCurrent() {
    CUcontext popped;
    if (contextIsValid)
        cuCtxPopCurrent(&popped);
}

CUmodule CudaContext::createModule(const string source, const char* optimizationFlags) {
    return createModule(source, map<string, string>(), optimizationFlags);
}

CUmodule CudaContext::createModule(const string source, const map<string, string>& defines, const char* optimizationFlags) {
    string bits = intToString(8*sizeof(void*));
    string options = (optimizationFlags == NULL ? defaultOptimizationOptions : string(optimizationFlags));
    stringstream src;
    if (!options.empty())
        src << "// Compilation Options: " << options << endl << endl;
    for (auto& pair : compilationDefines) {
        // Query defines to avoid duplicate variables
        if (defines.find(pair.first) == defines.end()) {
            src << "#define " << pair.first;
            if (!pair.second.empty())
                src << " " << pair.second;
            src << endl;
        }
    }
    if (!compilationDefines.empty())
        src << endl;
    if (useDoublePrecision) {
        src << "typedef double real;\n";
        src << "typedef double2 real2;\n";
        src << "typedef double3 real3;\n";
        src << "typedef double4 real4;\n";
    }
    else {
        src << "typedef float real;\n";
        src << "typedef float2 real2;\n";
        src << "typedef float3 real3;\n";
        src << "typedef float4 real4;\n";
    }
    if (useDoublePrecision || useMixedPrecision) {
        src << "typedef double mixed;\n";
        src << "typedef double2 mixed2;\n";
        src << "typedef double3 mixed3;\n";
        src << "typedef double4 mixed4;\n";
    }
    else {
        src << "typedef float mixed;\n";
        src << "typedef float2 mixed2;\n";
        src << "typedef float3 mixed3;\n";
        src << "typedef float4 mixed4;\n";
    }
    src << "typedef unsigned int tileflags;\n";
    src << CudaKernelSources::common << endl;
    for (auto& pair : defines) {
        src << "#define " << pair.first;
        if (!pair.second.empty())
            src << " " << pair.second;
        src << endl;
    }
    if (!defines.empty())
        src << endl;
    src << source << endl;
    
    // Determine what architecture to compile for.

    int maxCompilerArchitecture;
#if CUDA_VERSION < 11020
    // CUDA versions before 11.2 can't query the compiler to see what it supports.
    
    maxCompilerArchitecture = 75;
#else
    int numArchs;
    CHECK_NVRTC_RESULT(nvrtcGetNumSupportedArchs(&numArchs), "Error querying supported architectures");
    vector<int> archs(numArchs);
    CHECK_NVRTC_RESULT(nvrtcGetSupportedArchs(archs.data()), "Error querying supported architectures");
    maxCompilerArchitecture = archs.back();
#endif
    string compileArchitecture = intToString(min(gpuArchitecture, maxCompilerArchitecture));

    // See whether we already have PTX for this kernel cached.

    CSHA1 sha1;
    sha1.Update((const UINT_8*) src.str().c_str(), src.str().size());
    sha1.Final();
    UINT_8 hash[20];
    sha1.GetHash(hash);
    stringstream cacheFile;
    cacheFile << cacheDir;
    cacheFile.flags(ios::hex);
    for (int i = 0; i < 20; i++)
        cacheFile << setw(2) << setfill('0') << (int) hash[i];
    cacheFile << '_' << compileArchitecture << '_' << bits;
    CUmodule module;
    if (cuModuleLoad(&module, cacheFile.str().c_str()) == CUDA_SUCCESS)
        return module;

    // Select a name for the output file.

    stringstream tempFileName;
    tempFileName << "openmmTempKernel" << this; // Include a pointer to this context as part of the filename to avoid collisions.
    tempFileName << "_" << this_thread::get_id();
    string outputFile = (tempDir+tempFileName.str()+".ptx");

    // Split the command line flags into an array of options.
    
    string flags = "-arch=compute_"+compileArchitecture+" "+options;
    stringstream flagsStream(flags);
    string flag;
    vector<string> splitFlags;
    while (flagsStream >> flag)
        splitFlags.push_back(flag);
    int numOptions = splitFlags.size();
    vector<const char*> optionsVec(numOptions);
    for (int i = 0; i < numOptions; i++)
        optionsVec[i] = &splitFlags[i][0];
    
    // Compile the program to PTX.
    
    nvrtcProgram program;
    CHECK_NVRTC_RESULT(nvrtcCreateProgram(&program, src.str().c_str(), NULL, 0, NULL, NULL), "Error creating program");
    try {
        nvrtcResult result = nvrtcCompileProgram(program, optionsVec.size(), &optionsVec[0]);
        if (result != NVRTC_SUCCESS) {
            size_t logSize;
            nvrtcGetProgramLogSize(program, &logSize);
            vector<char> log(logSize);
            nvrtcGetProgramLog(program, &log[0]);
            throw OpenMMException("Error compiling program: "+string(&log[0]));
        }
        size_t ptxSize;
        nvrtcGetPTXSize(program, &ptxSize);
        vector<char> ptx(ptxSize);
        nvrtcGetPTX(program, &ptx[0]);
        nvrtcDestroyProgram(&program);

        // If possible, write the PTX out to a temporary file so we can cache it for later use.

        bool wroteCache = false;
        try {
            ofstream out(outputFile.c_str());
            out << string(&ptx[0]);
            out.close();
            if (!out.fail())
                wroteCache = true;
        }
        catch (...) {
            // Ignore.
        }
        if (!wroteCache) {
            // An error occurred.  Possibly we don't have permission to write to the temp directory.  Just try to load the module directly.

            CHECK_RESULT2(cuModuleLoadDataEx(&module, &ptx[0], 0, NULL, NULL), "Error loading CUDA module");
            return module;
        }
    }
    catch (...) {
        nvrtcDestroyProgram(&program);
        throw;
    }
    try {
        CUresult result = cuModuleLoad(&module, outputFile.c_str());
        if (result != CUDA_SUCCESS) {
            std::stringstream m;
            m<<"Error loading CUDA module: "<<getErrorString(result)<<" ("<<result<<")";
            throw OpenMMException(m.str());
        }
        if (rename(outputFile.c_str(), cacheFile.str().c_str()) != 0)
            remove(outputFile.c_str());
        return module;
    }
    catch (...) {
        remove(outputFile.c_str());
        throw;
    }
}

CUfunction CudaContext::getKernel(CUmodule& module, const string& name) {
    CUfunction function;
    CUresult result = cuModuleGetFunction(&function, module, name.c_str());
    if (result != CUDA_SUCCESS) {
        std::stringstream m;
        m<<"Error creating kernel "<<name<<": "<<getErrorString(result)<<" ("<<result<<")";
        throw OpenMMException(m.str());
    }
    return function;
}

vector<ComputeContext*> CudaContext::getAllContexts() {
    vector<ComputeContext*> result;
    for (CudaContext* c : platformData.contexts)
        result.push_back(c);
    return result;
}

double& CudaContext::getEnergyWorkspace() {
    return platformData.contextEnergy[contextIndex];
}

ComputeQueue CudaContext::createQueue() {
    return shared_ptr<ComputeQueueImpl>(new CudaQueue());
}

CUstream CudaContext::getCurrentStream() {
    return dynamic_cast<CudaQueue*>(currentQueue.get())->getStream();
}

CudaArray* CudaContext::createArray() {
    return new CudaArray();
}

ComputeEvent CudaContext::createEvent() {
    return shared_ptr<ComputeEventImpl>(new CudaEvent(*this));
}

ComputeSort CudaContext::createSort(ComputeSortImpl::SortTrait* trait, unsigned int length, bool uniform) {
    return shared_ptr<ComputeSortImpl>(new CudaSort(*this, trait, length, uniform));
}

ComputeProgram CudaContext::compileProgram(const std::string source, const std::map<std::string, std::string>& defines) {
    CUmodule module = createModule(CudaKernelSources::vectorOps+source, defines);
    return shared_ptr<ComputeProgramImpl>(new CudaProgram(*this, module));
}

CudaArray& CudaContext::unwrap(ArrayInterface& array) const {
    CudaArray* cuarray;
    ComputeArray* wrapper = dynamic_cast<ComputeArray*>(&array);
    if (wrapper != NULL)
        cuarray = dynamic_cast<CudaArray*>(&wrapper->getArray());
    else
        cuarray = dynamic_cast<CudaArray*>(&array);
    if (cuarray == NULL)
        throw OpenMMException("Array argument is not an CudaArray");
    return *cuarray;
}

std::string CudaContext::getErrorString(CUresult result) {
    const char* message;
    if (cuGetErrorName(result, &message) == CUDA_SUCCESS)
        return string(message);
    return "CUDA error";
}

void CudaContext::executeKernel(CUfunction kernel, void** arguments, int threads, int blockSize, unsigned int sharedSize) {
    if (blockSize == -1)
        blockSize = ThreadBlockSize;
    int gridSize = std::min((threads+blockSize-1)/blockSize, numThreadBlocks);
    CUresult result = cuLaunchKernel(kernel, gridSize, 1, 1, blockSize, 1, 1, sharedSize, getCurrentStream(), arguments, NULL);
    if (result != CUDA_SUCCESS) {
        stringstream str;
        str<<"Error invoking kernel: "<<getErrorString(result)<<" ("<<result<<")";
        throw OpenMMException(str.str());
    }
}

int CudaContext::computeThreadBlockSize(double memory) const {
    int maxShared;
    CHECK_RESULT2(cuDeviceGetAttribute(&maxShared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device), "Error querying device property");
    int max = (int) (maxShared/memory);
    if (max < 64)
        return 32;
    int threads = 64;
    while (threads+64 < max)
        threads += 64;
    return threads;
}

void CudaContext::clearBuffer(ArrayInterface& array) {
    clearBuffer(unwrap(array).getDevicePointer(), array.getSize()*array.getElementSize());
}

void CudaContext::clearBuffer(CUdeviceptr memory, int size) {
    int words = size/4;
    void* args[] = {&memory, &words};
    executeKernel(clearBufferKernel, args, max(1, (words+3)/4), 256);
}

void CudaContext::addAutoclearBuffer(ArrayInterface& array) {
    addAutoclearBuffer(unwrap(array).getDevicePointer(), array.getSize()*array.getElementSize());
}

void CudaContext::addAutoclearBuffer(CUdeviceptr memory, int size) {
    autoclearBuffers.push_back(memory);
    autoclearBufferSizes.push_back(size/4);
}

void CudaContext::clearAutoclearBuffers() {
    clearAutoclearBuffers(true);
}

bool CudaContext::canSkipStepGraphForceClear() const {
    return (hasFastForce() && !longForceExternallyUsed && !hasZeroMassAtom &&
            integration != NULL && !integration->hasVirtualSites() &&
            integration->canUseFusedLangevinMiddle() && pmeDirectForceClaimCount <= 1);
}

void CudaContext::ensureForcesCleanForStepGraph() {
    if (!stepGraphSkipsForceClear || forcesCleanForStepGraph)
        return;
    ContextSelector selector(*this);
    CUdeviceptr b0 = force.getDevicePointer();
    int s0 = (force.getSize()*force.getElementSize())/4;
    CUdeviceptr b1 = fastForce.getDevicePointer();
    int s1 = (fastForce.getSize()*fastForce.getElementSize())/4;
    CUdeviceptr b2 = pmeForce.getDevicePointer();
    int s2 = (pmeForce.getSize()*pmeForce.getElementSize())/4;
    CUdeviceptr b3 = longForceDirty.getDevicePointer();
    int s3 = 1;
    void* args[] = {&b0, &s0, &b1, &s1, &b2, &s2, &b3, &s3};
    int maxWords = max(max(max(s0, s1), s2), s3);
    executeKernel(clearFourBuffersKernel, args, max(1, (maxWords+3)/4), 256);
    forcesCleanForStepGraph = true;
}

void CudaContext::markLongForceDirtyOnDevice() {
    if (!hasFastForce())
        return;
    forcesCleanForStepGraph = false;
    int one = 1;
    void* args[] = {&longForceDirty.getDevicePointer(), &one};
    executeKernel(setIntValueKernel, args, 1, 1);
}

void CudaContext::mergeFastAndPmeForce() {
    if (!hasFastForce())
        return;
    if (!isCapturingAnyGraph())
        forcesCleanForStepGraph = false;
    void* args[] = {&force.getDevicePointer(), &fastForce.getDevicePointer(), &pmeForce.getDevicePointer(), &longForceDirty.getDevicePointer(), &numAtoms, &paddedNumAtoms};
    executeKernel(mergeFastForceKernel, args, numAtoms, 256);
}

void CudaContext::prepareFusedCMMotion() {
    if (!hasFusedCMMotion())
        return;
    double activeFlag = 1.0;
    void* clearArgs[] = {&cmState.getDevicePointer(), &cmInvTotalMass, &activeFlag};
    executeKernel(clearFusedCMStateKernel, clearArgs, 1, 1);
    void* calcArgs[] = {&velm.getDevicePointer(), &numAtoms, &cmState.getDevicePointer(), &cmInvTotalMass};
    executeKernel(calcFusedCMVelKernel, calcArgs, numAtoms, 256);
}

void CudaContext::clearFusedCMVel() {
    if (!hasFusedCMMotion())
        return;
    double activeFlag = 0.0;
    void* clearArgs[] = {&cmState.getDevicePointer(), &cmInvTotalMass, &activeFlag};
    executeKernel(clearFusedCMStateKernel, clearArgs, 1, 1);
}

void CudaContext::clearAutoclearBuffers(bool includeEnergy) {
    vector<CUdeviceptr> bufs;
    vector<int> sizes;
    const bool skipForce = (stepGraphCapturing && stepGraphSkipsForceClear);
    const CUdeviceptr forcePtr = force.getDevicePointer();
    const CUdeviceptr fastForcePtr = (hasFastForce() ? fastForce.getDevicePointer() : 0);
    const CUdeviceptr pmeForcePtr = (hasFastForce() ? pmeForce.getDevicePointer() : 0);
    bufs.reserve(autoclearBuffers.size() + 2);
    sizes.reserve(autoclearBufferSizes.size() + 2);
    for (size_t i = 0; i < autoclearBuffers.size(); i++) {
        if (skipForce && (autoclearBuffers[i] == forcePtr || autoclearBuffers[i] == fastForcePtr || autoclearBuffers[i] == pmeForcePtr))
            continue;
        bufs.push_back(autoclearBuffers[i]);
        sizes.push_back(autoclearBufferSizes[i]);
    }
    if (!skipForce && hasFastForce()) {
        bufs.push_back(longForceDirty.getDevicePointer());
        sizes.push_back(1);
    }
    if (includeEnergy && energyBuffer.isInitialized()) {
        bufs.push_back(energyBuffer.getDevicePointer());
        sizes.push_back((energyBuffer.getSize()*energyBuffer.getElementSize())/4);
    }
    int base = 0;
    int total = sizes.size();
    while (total-base >= 6) {
        void* args[] = {&bufs[base], &sizes[base],
                        &bufs[base+1], &sizes[base+1],
                        &bufs[base+2], &sizes[base+2],
                        &bufs[base+3], &sizes[base+3],
                        &bufs[base+4], &sizes[base+4],
                        &bufs[base+5], &sizes[base+5]};
        int maxWords = max(max(max(max(max(sizes[base], sizes[base+1]), sizes[base+2]), sizes[base+3]), sizes[base+4]), sizes[base+5]);
        executeKernel(clearSixBuffersKernel, args, max(1, (maxWords+3)/4), 256);
        base += 6;
    }
    if (total-base == 5) {
        void* args[] = {&bufs[base], &sizes[base],
                        &bufs[base+1], &sizes[base+1],
                        &bufs[base+2], &sizes[base+2],
                        &bufs[base+3], &sizes[base+3],
                        &bufs[base+4], &sizes[base+4]};
        int maxWords = max(max(max(max(sizes[base], sizes[base+1]), sizes[base+2]), sizes[base+3]), sizes[base+4]);
        executeKernel(clearFiveBuffersKernel, args, max(1, (maxWords+3)/4), 256);
    }
    else if (total-base == 4) {
        void* args[] = {&bufs[base], &sizes[base],
                        &bufs[base+1], &sizes[base+1],
                        &bufs[base+2], &sizes[base+2],
                        &bufs[base+3], &sizes[base+3]};
        int maxWords = max(max(max(sizes[base], sizes[base+1]), sizes[base+2]), sizes[base+3]);
        executeKernel(clearFourBuffersKernel, args, max(1, (maxWords+3)/4), 256);
    }
    else if (total-base == 3) {
        void* args[] = {&bufs[base], &sizes[base],
                        &bufs[base+1], &sizes[base+1],
                        &bufs[base+2], &sizes[base+2]};
        int maxWords = max(max(sizes[base], sizes[base+1]), sizes[base+2]);
        executeKernel(clearThreeBuffersKernel, args, max(1, (maxWords+3)/4), 256);
    }
    else if (total-base == 2) {
        void* args[] = {&bufs[base], &sizes[base],
                        &bufs[base+1], &sizes[base+1]};
        int maxWords = max(sizes[base], sizes[base+1]);
        executeKernel(clearTwoBuffersKernel, args, max(1, (maxWords+3)/4), 256);
    }
    else if (total-base == 1) {
        clearBuffer(bufs[base], sizes[base]*4);
    }
}

double CudaContext::reduceEnergy() {
    int bufferSize = energyBuffer.getSize();
    int workGroupSize  = 512;
    void* args[] = {&energyBuffer.getDevicePointer(), &energySum.getDevicePointer(), &bufferSize, &workGroupSize};
    executeKernel(reduceEnergyKernel, args, workGroupSize*energySum.getSize(), workGroupSize, workGroupSize*energyBuffer.getElementSize());
    if (feGraphCapturing)
        return 0.0;
    energySum.download(pinnedBuffer);
    double result = 0;
    if (getUseDoublePrecision() || getUseMixedPrecision()) {
        for (int i = 0; i < energySum.getSize(); i++)
            result += ((double*) pinnedBuffer)[i];
    }
    else {
        for (int i = 0; i < energySum.getSize(); i++)
            result += ((float*) pinnedBuffer)[i];
    }
    return result;
}

void CudaContext::setCharges(const vector<double>& charges) {
    if (!chargeBuffer.isInitialized())
        chargeBuffer.initialize(*this, numAtoms, useDoublePrecision ? sizeof(double) : sizeof(float), "chargeBuffer");
    vector<double> c(numAtoms);
    for (int i = 0; i < numAtoms; i++)
        c[i] = charges[i];
    chargeBuffer.upload(c, true);
    void* args[] = {&chargeBuffer.getDevicePointer(), &posq.getDevicePointer(), &atomIndexDevice.getDevicePointer(), &numAtoms};
    executeKernel(setChargesKernel, args, numAtoms);
}

bool CudaContext::requestPosqCharges() {
    bool allow = !hasAssignedPosqCharges;
    hasAssignedPosqCharges = true;
    return allow;
}

void CudaContext::addEnergyParameterDerivative(const string& param) {
    // See if this parameter has already been registered.
    
    for (int i = 0; i < energyParamDerivNames.size(); i++)
        if (param == energyParamDerivNames[i])
            return;
    energyParamDerivNames.push_back(param);
}

void CudaContext::flushQueue() {
    cuStreamSynchronize(getCurrentStream());
}

vector<int> CudaContext::getDevicePrecedence() {
    int numDevices;
    CUdevice thisDevice;
    string errorMessage = "Error initializing Context";
    vector<pair<pair<int, int>, int> > devices;

    CHECK_RESULT(cuDeviceGetCount(&numDevices));
    for (int i = 0; i < numDevices; i++) {
        CHECK_RESULT(cuDeviceGet(&thisDevice, i));
        int major, minor, clock, multiprocessors, speed;
        CHECK_RESULT(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, thisDevice));
        CHECK_RESULT(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, thisDevice));
        if (major == 1 && minor < 2)
            continue;

        if ((useDoublePrecision || useMixedPrecision) && (major+0.1*minor < 1.3))
            continue;

        CHECK_RESULT(cuDeviceGetAttribute(&clock, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, thisDevice));
        CHECK_RESULT(cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, thisDevice));
        speed = clock*multiprocessors;
        pair<int, int> deviceProperties = std::make_pair(major, speed);
        devices.push_back(std::make_pair(deviceProperties, -i));
    }

    // sort first by compute capability (higher is better), then speed
    // (higher is better), and finally device index (lower is better)
    std::sort(devices.begin(), devices.end());
    std::reverse(devices.begin(), devices.end());

    vector<int> precedence;
    for (int i = 0; i < static_cast<int>(devices.size()); i++) {
        precedence.push_back(-devices[i].second);
    }

    return precedence;
}

unsigned int CudaContext::getEventFlags() {
    unsigned int flags = CU_EVENT_DISABLE_TIMING;
    if (useBlockingSync)
        flags += CU_EVENT_BLOCKING_SYNC;
    return flags;
}

void CudaContext::onPeriodicBoxVectorsUpdated() {
    if (useDeviceBox && deviceBoxFloat.isInitialized())
        uploadDeviceBoxFloat();
    if (!useDeviceBox || (stepGraphExec != NULL && !stepGraphBoxIndependent))
        forceNextStepNoGraph = true;
}

void CudaContext::uploadDeviceBoxFloat() {
    if (!useDeviceBox || !deviceBoxFloat.isInitialized() || pinnedDeviceBox == NULL)
        return;
    ContextSelector selector(*this);
    int slot = pinnedDeviceBoxSlot;
    pinnedDeviceBoxSlot = (pinnedDeviceBoxSlot + 1) & 7;
    float4* dst = pinnedDeviceBox + slot * 8;
    dst[0] = periodicBoxSizeFloat;
    dst[1] = invPeriodicBoxSizeFloat;
    dst[2] = periodicBoxVecXFloat;
    dst[3] = periodicBoxVecYFloat;
    dst[4] = periodicBoxVecZFloat;
    double det = periodicBoxVecX.x * periodicBoxVecY.y * periodicBoxVecZ.z;
    double scale = (det != 0.0 ? 1.0 / det : 0.0);
    dst[5] = make_float4((float)(periodicBoxVecY.y * periodicBoxVecZ.z * scale), 0.0f, 0.0f, 0.0f);
    dst[6] = make_float4((float)(-periodicBoxVecY.x * periodicBoxVecZ.z * scale), (float)(periodicBoxVecX.x * periodicBoxVecZ.z * scale), 0.0f, 0.0f);
    dst[7] = make_float4((float)((periodicBoxVecY.x * periodicBoxVecZ.y - periodicBoxVecY.y * periodicBoxVecZ.x) * scale),
                         (float)(-periodicBoxVecX.x * periodicBoxVecZ.y * scale),
                         (float)(periodicBoxVecX.x * periodicBoxVecY.y * scale), 0.0f);
    CUstream stream = (defaultQueue != NULL ? static_pointer_cast<CudaQueue>(defaultQueue)->getStream() : getCurrentStream());
    CHECK_RESULT2(cuMemcpyHtoDAsync(deviceBoxFloat.getDevicePointer(), dst, 8*sizeof(float4), stream), "Error uploading device box vectors");
    if (deviceBoxDouble.isInitialized() && pinnedDeviceBoxDouble != NULL) {
        double4* ddst = pinnedDeviceBoxDouble + slot * 4;
        ddst[0] = periodicBoxVecX;
        ddst[1] = periodicBoxVecY;
        ddst[2] = periodicBoxVecZ;
        ddst[3] = invPeriodicBoxSize;
        CHECK_RESULT2(cuMemcpyHtoDAsync(deviceBoxDouble.getDevicePointer(), ddst, 4*sizeof(double4), stream), "Error uploading device box double vectors");
    }
}

bool CudaContext::supportsStepGraph() const {
    return (platformData.contexts.size() == 1 && !stepGraphDisabled && !isLinkedContext);
}

bool CudaContext::hasValidStepGraph(int groups) const {
    if (stepGraphExec == NULL || stepGraphInvalidated || stepGraphForceGroups != groups)
        return false;
    if (stepGraphSkipsForceClear != canSkipStepGraphForceClear())
        return false;
    if (stepGraphBoxIndependent)
        return true;
    return (periodicBoxVecX.x == graphBoxVecX.x && periodicBoxVecX.y == graphBoxVecX.y && periodicBoxVecX.z == graphBoxVecX.z &&
            periodicBoxVecY.x == graphBoxVecY.x && periodicBoxVecY.y == graphBoxVecY.y && periodicBoxVecY.z == graphBoxVecY.z &&
            periodicBoxVecZ.x == graphBoxVecZ.x && periodicBoxVecZ.y == graphBoxVecZ.y && periodicBoxVecZ.z == graphBoxVecZ.z);
}

bool CudaContext::beginStepGraphCapture(int groups) {
    if (!supportsStepGraph())
        return false;
    ContextSelector selector(*this);
    CUresult r = cuStreamBeginCapture(getCurrentStream(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (r != CUDA_SUCCESS) {
        stepGraphDisabled = true;
        return false;
    }
    stepGraphCapturing = true;
    stepGraphForceGroups = groups;
    stepGraphBoxIndependent = useDeviceBox;
    stepGraphSkipsForceClear = canSkipStepGraphForceClear();
    return true;
}

bool CudaContext::endStepGraphCapture() {
    ContextSelector selector(*this);
    stepGraphCapturing = false;
    CUgraph graph = NULL;
    CUresult r = cuStreamEndCapture(getCurrentStream(), &graph);
    if (r != CUDA_SUCCESS || graph == NULL) {
        stepGraphDisabled = true;
        return false;
    }
    auto destroyMultiGraphs = [&]() {
        if (stepGraphExec3 != NULL) { cuGraphExecDestroy(stepGraphExec3); stepGraphExec3 = NULL; }
        if (stepGraphExec4 != NULL) { cuGraphExecDestroy(stepGraphExec4); stepGraphExec4 = NULL; }
        if (stepGraphExec8 != NULL) { cuGraphExecDestroy(stepGraphExec8); stepGraphExec8 = NULL; }
        if (stepGraphExec12 != NULL) { cuGraphExecDestroy(stepGraphExec12); stepGraphExec12 = NULL; }
        if (stepGraphExec24 != NULL) { cuGraphExecDestroy(stepGraphExec24); stepGraphExec24 = NULL; }
    };
    auto buildChainedExec = [&](int n) -> CUgraphExec {
        CUgraph chained = NULL;
        if (cuGraphCreate(&chained, 0) != CUDA_SUCCESS)
            return NULL;
        CUgraphNode prev = NULL;
        for (int i = 0; i < n; i++) {
            CUgraphNode node = NULL;
            CUresult cr = cuGraphAddChildGraphNode(&node, chained, (prev != NULL ? &prev : NULL), (prev != NULL ? 1 : 0), graph);
            if (cr != CUDA_SUCCESS) {
                cuGraphDestroy(chained);
                return NULL;
            }
            prev = node;
        }
        CUgraphExec exec = NULL;
        CUresult ir = cuGraphInstantiateWithFlags(&exec, chained, 0);
        cuGraphDestroy(chained);
        if (ir != CUDA_SUCCESS)
            return NULL;
        return exec;
    };
    bool updated = false;
    if (stepGraphExec != NULL && !stepGraphInvalidated && !stepGraphBoxIndependent) {
        CUgraphExecUpdateResultInfo updateInfo = {};
        CUresult ur = cuGraphExecUpdate(stepGraphExec, graph, &updateInfo);
        if (ur == CUDA_SUCCESS && updateInfo.result == CU_GRAPH_EXEC_UPDATE_SUCCESS)
            updated = true;
    }
    if (!updated) {
        destroyMultiGraphs();
        if (stepGraphExec != NULL) {
            cuGraphExecDestroy(stepGraphExec);
            stepGraphExec = NULL;
        }
        CUresult ir = cuGraphInstantiateWithFlags(&stepGraphExec, graph, 0);
        if (ir != CUDA_SUCCESS) {
            cuGraphDestroy(graph);
            stepGraphDisabled = true;
            return false;
        }
        if (stepGraphBoxIndependent) {
            stepGraphExec3 = buildChainedExec(3);
            stepGraphExec4 = buildChainedExec(4);
            stepGraphExec8 = buildChainedExec(8);
            stepGraphExec12 = buildChainedExec(12);
            stepGraphExec24 = buildChainedExec(24);
        }
    }
    else {
        destroyMultiGraphs();
    }
    cuGraphDestroy(graph);
    stepGraphInvalidated = false;
    graphBoxVecX = periodicBoxVecX;
    graphBoxVecY = periodicBoxVecY;
    graphBoxVecZ = periodicBoxVecZ;
    return true;
}

void CudaContext::launchStepGraph(int count) {
    ContextSelector selector(*this);
    ensureForcesCleanForStepGraph();
    CUstream stream = getCurrentStream();
    int rem = count;
    if (rem >= 16 && stepGraphExec != NULL && stepGraphExec3 != NULL && stepGraphExec8 != NULL && stepGraphExec12 != NULL) {
        // Kick off a 1-step graph immediately so the GPU starts running while the CPU submits larger chunks.
        CUresult r = cuGraphLaunch(stepGraphExec, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching CUDA step graph: "+getErrorString(r));
        rem -= 1;
        if (rem >= 3) {
            r = cuGraphLaunch(stepGraphExec3, stream);
            if (r != CUDA_SUCCESS)
                throw OpenMMException("Error launching 3-step CUDA graph: "+getErrorString(r));
            rem -= 3;
        }
        if (rem >= 8) {
            r = cuGraphLaunch(stepGraphExec8, stream);
            if (r != CUDA_SUCCESS)
                throw OpenMMException("Error launching 8-step CUDA graph: "+getErrorString(r));
            rem -= 8;
        }
        while (rem >= 12) {
            r = cuGraphLaunch(stepGraphExec12, stream);
            if (r != CUDA_SUCCESS)
                throw OpenMMException("Error launching 12-step CUDA graph: "+getErrorString(r));
            rem -= 12;
        }
    }
    while (rem >= 24 && stepGraphExec24 != NULL) {
        CUresult r = cuGraphLaunch(stepGraphExec24, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching 24-step CUDA graph: "+getErrorString(r));
        rem -= 24;
    }
    while (rem >= 12 && stepGraphExec12 != NULL) {
        CUresult r = cuGraphLaunch(stepGraphExec12, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching 12-step CUDA graph: "+getErrorString(r));
        rem -= 12;
    }
    while (rem >= 8 && stepGraphExec8 != NULL) {
        CUresult r = cuGraphLaunch(stepGraphExec8, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching 8-step CUDA graph: "+getErrorString(r));
        rem -= 8;
    }
    while (rem >= 4 && stepGraphExec4 != NULL) {
        CUresult r = cuGraphLaunch(stepGraphExec4, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching 4-step CUDA graph: "+getErrorString(r));
        rem -= 4;
    }
    while (rem >= 3 && stepGraphExec3 != NULL) {
        CUresult r = cuGraphLaunch(stepGraphExec3, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching 3-step CUDA graph: "+getErrorString(r));
        rem -= 3;
    }
    while (rem > 0) {
        CUresult r = cuGraphLaunch(stepGraphExec, stream);
        if (r != CUDA_SUCCESS)
            throw OpenMMException("Error launching CUDA step graph: "+getErrorString(r));
        rem--;
    }
    if (stepGraphSkipsForceClear)
        forcesCleanForStepGraph = true;
}

int CudaContext::getMaxGraphBatchSteps() const {
    if (!supportsStepGraph() || atomsWereReordered || forceNextReorder || forceNextStepNoGraph)
        return 0;
    if (nonbonded != NULL && (!nonbonded->isBoxSizeValid() || nonbonded->getForceRebuildNeighborList()))
        return 0;
    int maxSteps = 250 - stepsSinceReorder;
    if (nonbonded != NULL && nonbonded->getUseNeighborList())
        maxSteps = min(maxSteps, nonbonded->getStepsUntilCountCheck());
    if (pmeStepsToSortPtr != NULL)
        maxSteps = min(maxSteps, *pmeStepsToSortPtr);
    return max(0, maxSteps);
}

bool CudaContext::supportsForceEnergyGraph() const {
    return (platformData.contexts.size() == 1 && !feGraphDisabled && !isLinkedContext && useDeviceBox && energyParamDerivNames.empty());
}

bool CudaContext::hasValidForceEnergyGraph(int groups, bool skipMerge) const {
    bool wantSkip = (skipMerge && canSkipStepGraphForceClear());
    return (forceEnergyGraphExec != NULL && !feGraphInvalidated && feGraphBoxIndependent && feGraphForceGroups == groups && feGraphSkipsMerge == wantSkip);
}

bool CudaContext::beginForceEnergyGraphCapture(int groups, bool skipMerge) {
    if (!supportsForceEnergyGraph() || atomsWereReordered || forceNextReorder)
        return false;
    if (nonbonded != NULL && (!nonbonded->isBoxSizeValid() || nonbonded->getForceRebuildNeighborList()))
        return false;
    if (hostBoxDirty)
        syncHostBoxFromDevice();
    ContextSelector selector(*this);
    CUresult r = cuStreamBeginCapture(getCurrentStream(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (r != CUDA_SUCCESS) {
        feGraphDisabled = true;
        return false;
    }
    feGraphCapturing = true;
    feGraphForceGroups = groups;
    feGraphBoxIndependent = useDeviceBox;
    feGraphSkipsMerge = (skipMerge && canSkipStepGraphForceClear());
    feHostC0 = 0.0;
    feHostC1 = 0.0;
    return true;
}

bool CudaContext::endForceEnergyGraphCapture(double hostEnergy) {
    ContextSelector selector(*this);
    feGraphCapturing = false;
    CUgraph graph = NULL;
    CUresult r = cuStreamEndCapture(getCurrentStream(), &graph);
    if (r != CUDA_SUCCESS || graph == NULL) {
        feGraphDisabled = true;
        return false;
    }
    double vol = periodicBoxVecX.x * periodicBoxVecY.y * periodicBoxVecZ.z;
    double expectedHost = feHostC0 + (vol != 0.0 ? feHostC1 / vol : 0.0);
    if (!feGraphBoxIndependent || !getForcesValid() || fabs(hostEnergy - expectedHost) > 1e-7 * max(1.0, fabs(hostEnergy))) {
        cuGraphDestroy(graph);
        feGraphDisabled = true;
        return false;
    }
    if (forceEnergyGraphExec != NULL) {
        cuGraphExecDestroy(forceEnergyGraphExec);
        forceEnergyGraphExec = NULL;
    }
    CUresult ir = cuGraphInstantiateWithFlags(&forceEnergyGraphExec, graph, 0);
    cuGraphDestroy(graph);
    if (ir != CUDA_SUCCESS) {
        feGraphDisabled = true;
        return false;
    }
    feGraphInvalidated = false;
    return true;
}

bool CudaContext::launchForceEnergyGraphAsync(int slot, double& hostEnergyOut) {
    if (forceEnergyGraphExec == NULL || feGraphInvalidated || !feGraphBoxIndependent)
        return false;
    if (nonbonded != NULL && !nonbonded->isBoxSizeValid())
        return false;
    if (slot == 0 && (atomsWereReordered || forceNextReorder || (nonbonded != NULL && nonbonded->getForceRebuildNeighborList())))
        return false;
    ContextSelector selector(*this);
    forcesCleanForStepGraph = false;
    CUstream stream = getCurrentStream();
    CUresult r = cuGraphLaunch(forceEnergyGraphExec, stream);
    if (r != CUDA_SUCCESS)
        throw OpenMMException("Error launching force-energy CUDA graph: "+getErrorString(r));
    if (nonbonded != NULL)
        nonbonded->enqueueCountDownload(slot == 0 ? pinnedBarostatCount0 : pinnedBarostatCount1);
    if (slot == 0)
        energySum.download(pinnedEnergySum0, false);
    double vol = periodicBoxVecX.x * periodicBoxVecY.y * periodicBoxVecZ.z;
    hostEnergyOut = feHostC0 + (vol != 0.0 ? feHostC1 / vol : 0.0);
    computeForceCount++;
    return true;
}

bool CudaContext::finishBarostatForceEnergyAsync(double& initialEnergy, double& finalEnergy, double initialHostEnergy, double finalHostEnergy) {
    ContextSelector selector(*this);
    energySum.download(pinnedEnergySum1, true);
    if (nonbonded != NULL && !nonbonded->checkDownloadedCounts(pinnedBarostatCount0, pinnedBarostatCount1))
        return false;
    double e0 = 0.0, e1 = 0.0;
    int n = energySum.getSize();
    if (getUseDoublePrecision() || getUseMixedPrecision()) {
        const double* p0 = (const double*) pinnedEnergySum0;
        const double* p1 = (const double*) pinnedEnergySum1;
        for (int i = 0; i < n; i++) {
            e0 += p0[i];
            e1 += p1[i];
        }
    }
    else {
        const float* p0 = (const float*) pinnedEnergySum0;
        const float* p1 = (const float*) pinnedEnergySum1;
        for (int i = 0; i < n; i++) {
            e0 += p0[i];
            e1 += p1[i];
        }
    }
    initialEnergy = e0 + initialHostEnergy;
    finalEnergy = e1 + finalHostEnergy;
    return true;
}

bool CudaContext::supportsGpuAsyncBarostat() const {
    return (supportsForceEnergyGraph() && hasDeviceBoxFloat() && hasFastForce() &&
            !isLongForceExternallyUsed() && !hasZeroMassAtom &&
            integration != NULL && !integration->hasVirtualSites() &&
            integration->canUseFusedLangevinMiddle() && pmeDirectForceClaimCount <= 1 &&
            nonbonded != NULL && nonbonded->getUseNeighborList() && nonbonded->getNumTiles() > 0 &&
            deviceBoxDouble.isInitialized() && pinnedAsyncBarostatCounts[0] != NULL && asyncBarostatCountEvent[0] != NULL);
}

ArrayInterface& CudaContext::getNonbondedInteractionCount() {
    return nonbonded->getInteractionCount();
}

unsigned int CudaContext::getNonbondedMaxTiles() const {
    return (nonbonded != NULL ? nonbonded->getMaxTiles() : 0u);
}

unsigned int CudaContext::getNonbondedMaxSinglePairs() const {
    return (nonbonded != NULL ? nonbonded->getMaxSinglePairs() : 0u);
}

double CudaContext::getMinAllowedBoxSize() const {
    if (nonbonded == NULL || !nonbonded->getUseCutoff() || !nonbonded->getUsePeriodic())
        return 0.0;
    return 2.001 * nonbonded->getMaxCutoffDistance();
}

void CudaContext::syncHostBoxFromDevice() const {
    if (!hostBoxDirty)
        return;
    CudaContext* self = const_cast<CudaContext*>(this);
    ContextSelector selector(*self);
    double4 box[4];
    self->deviceBoxDouble.download(box);
    self->periodicBoxVecX = box[0];
    self->periodicBoxVecY = box[1];
    self->periodicBoxVecZ = box[2];
    self->periodicBoxVecXFloat = make_float4((float) box[0].x, (float) box[0].y, (float) box[0].z, 0.0f);
    self->periodicBoxVecYFloat = make_float4((float) box[1].x, (float) box[1].y, (float) box[1].z, 0.0f);
    self->periodicBoxVecZFloat = make_float4((float) box[2].x, (float) box[2].y, (float) box[2].z, 0.0f);
    self->periodicBoxSize = make_double4(box[0].x, box[1].y, box[2].z, 0.0);
    self->invPeriodicBoxSize = make_double4(1.0/box[0].x, 1.0/box[1].y, 1.0/box[2].z, 0.0);
    self->periodicBoxSizeFloat = make_float4((float) box[0].x, (float) box[1].y, (float) box[2].z, 0.0f);
    self->invPeriodicBoxSizeFloat = make_float4(1.0f/(float) box[0].x, 1.0f/(float) box[1].y, 1.0f/(float) box[2].z, 0.0f);
    self->hostBoxDirty = false;
}

bool CudaContext::checkAsyncBarostatHeadroom() {
    if (!supportsGpuAsyncBarostat())
        return false;
    if (atomsWereReordered || forceNextReorder)
        return false;
    int s = asyncBarostatSlot;
    if (asyncBarostatCountPending[s]) {
        ContextSelector selector(*this);
        CHECK_RESULT2(cuEventSynchronize(asyncBarostatCountEvent[s]), "Error synchronizing async barostat count event");
        asyncBarostatCountPending[s] = false;
        if (!nonbonded->updateFromAsyncCounts(pinnedAsyncBarostatCounts[s][0], pinnedAsyncBarostatCounts[s][1]))
            return false;
    }
    int o = s ^ 1;
    if (asyncBarostatCountPending[o]) {
        ContextSelector selector(*this);
        if (cuEventQuery(asyncBarostatCountEvent[o]) == CUDA_SUCCESS) {
            asyncBarostatCountPending[o] = false;
            if (!nonbonded->updateFromAsyncCounts(pinnedAsyncBarostatCounts[o][0], pinnedAsyncBarostatCounts[o][1]))
                return false;
        }
    }
    if (atomsWereReordered || forceNextReorder)
        return false;
    return nonbonded->hasSafeAsyncHeadroom();
}

bool CudaContext::launchForceEnergyGraphGpuOnly(int groups) {
    if (!hasValidForceEnergyGraph(groups, true))
        return false;
    ContextSelector selector(*this);
    forcesCleanForStepGraph = false;
    CUstream stream = getCurrentStream();
    CUresult r = cuGraphLaunch(forceEnergyGraphExec, stream);
    if (r != CUDA_SUCCESS)
        throw OpenMMException("Error launching GPU-async force-energy CUDA graph: "+getErrorString(r));
    computeForceCount++;
    return true;
}

void CudaContext::enqueueAsyncBarostatCountDownload(ArrayInterface& maxCountsBuf) {
    ContextSelector selector(*this);
    int s = asyncBarostatSlot;
    asyncBarostatSlot = s ^ 1;
    CudaArray& arr = unwrap(maxCountsBuf);
    arr.download(pinnedAsyncBarostatCounts[s], false);
    cuEventRecord(asyncBarostatCountEvent[s], getCurrentStream());
    asyncBarostatCountPending[s] = true;
    if (nonbonded != NULL)
        nonbonded->resetStepsSinceCountCheck();
}

void CudaContext::advanceGraphBatchCounters(int count, double stepSize) {
    time += count * stepSize;
    stepCount += count;
    computeForceCount += count;
    stepsSinceReorder += count;
    atomsWereReordered = false;
    if (nonbonded != NULL && nonbonded->getUseNeighborList())
        nonbonded->advanceStepsSinceCountCheck(count);
    if (pmeStepsToSortPtr != NULL)
        *pmeStepsToSortPtr -= count;
}

struct CudaContext::GpuMoleculeGroup {
    int numMolecules;
    int numAtomsPerMol;
    int contiguousAtoms;
    int singleMolOffset;
    CudaArray offsets;
    CudaArray atoms;
    CudaArray molBins;
    CudaSort* sorter;
    GpuMoleculeGroup() : numMolecules(0), numAtomsPerMol(0), contiguousAtoms(1), singleMolOffset(0), sorter(NULL) {}
    ~GpuMoleculeGroup() {
        delete sorter;
    }
};

namespace {
class ReorderSortTrait : public ComputeSortImpl::SortTrait {
    int getDataSize() const { return 8; }
    int getKeySize() const { return 4; }
    const char* getDataType() const { return "uint2"; }
    const char* getKeyType() const { return "unsigned int"; }
    const char* getMinKey() const { return "0u"; }
    const char* getMaxKey() const { return "0xffffffffu"; }
    const char* getMaxValue() const { return "make_uint2(0xffffffffu, 0xffffffffu)"; }
    const char* getSortKey() const { return "value.x"; }
};
}

void CudaContext::syncAtomIndexToHost() const {
    if (!hostAtomIndexDirty)
        return;
    CudaContext* self = const_cast<CudaContext*>(this);
    ContextSelector selector(*self);
    self->atomIndexDevice.download(atomIndex);
    hostAtomIndexDirty = false;
}

void CudaContext::syncPosCellOffsetsToHost() const {
    if (!hostPosCellOffsetsDirty)
        return;
    CudaContext* self = const_cast<CudaContext*>(this);
    ContextSelector selector(*self);
    self->posCellOffsetsDevice.download(posCellOffsets);
    hostPosCellOffsetsDirty = false;
}

void CudaContext::syncPosCellOffsetsToDevice() {
    ContextSelector selector(*this);
    posCellOffsetsDevice.upload(posCellOffsets);
    hasNonZeroCellOffsets = true;
}

void CudaContext::clearPosCellOffsets() {
    ContextSelector selector(*this);
    for (auto& offset : posCellOffsets)
        offset = mm_int4(0, 0, 0, 0);
    clearBuffer(posCellOffsetsDevice);
    hostPosCellOffsetsDirty = false;
    devicePosCellOffsetsDirty = false;
    hasNonZeroCellOffsets = false;
}

bool CudaContext::unwrapPositionsOnDevice(const Vec3& a, const Vec3& b, const Vec3& c) {
    if (devicePosCellOffsetsDirty) {
        bool anyNonZero = false;
        for (int i = 0; i < numAtoms; i++) {
            if (posCellOffsets[i].x != 0 || posCellOffsets[i].y != 0 || posCellOffsets[i].z != 0) {
                anyNonZero = true;
                break;
            }
        }
        if (!anyNonZero) {
            ContextSelector selector(*this);
            clearBuffer(posCellOffsetsDevice);
            devicePosCellOffsetsDirty = false;
            hasNonZeroCellOffsets = false;
            return false;
        }
        syncPosCellOffsetsToDevice();
        devicePosCellOffsetsDirty = false;
    }
    if (!hasNonZeroCellOffsets || numAtoms == 0)
        return false;
    ContextSelector selector(*this);
    double4 boxX = make_double4(a[0], a[1], a[2], 0.0);
    double4 boxY = make_double4(b[0], b[1], b[2], 0.0);
    double4 boxZ = make_double4(c[0], c[1], c[2], 0.0);
    int n = numAtoms;
    if (useMixedPrecision) {
        void* args[] = {&posq.getDevicePointer(), &posqCorrection.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(), &n, &boxX, &boxY, &boxZ};
        executeKernel(unwrapPositionsKernel, args, n, 256);
    }
    else {
        void* args[] = {&posq.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(), &n, &boxX, &boxY, &boxZ};
        executeKernel(unwrapPositionsKernel, args, n, 256);
    }
    hostPosCellOffsetsDirty = true;
    devicePosCellOffsetsDirty = false;
    hasNonZeroCellOffsets = false;
    return true;
}

void CudaContext::onMoleculeGroupsUpdated() {
    clearGpuReorder();
}

void CudaContext::clearGpuReorder() {
    for (GpuMoleculeGroup* g : gpuMoleculeGroups)
        delete g;
    gpuMoleculeGroups.clear();
    gpuReorderInitialized = false;
}

void CudaContext::initGpuReorder() {
    clearGpuReorder();
    int maxGroupAtoms = 0;
    for (const MoleculeGroup& mol : moleculeGroups) {
        if (mol.offsets.empty() || mol.atoms.empty())
            continue;
        GpuMoleculeGroup* g = new GpuMoleculeGroup();
        g->numMolecules = (int) mol.offsets.size();
        g->numAtomsPerMol = (int) mol.atoms.size();
        g->contiguousAtoms = 1;
        for (int j = 0; j < g->numAtomsPerMol; j++) {
            if (mol.atoms[j] != j) {
                g->contiguousAtoms = 0;
                break;
            }
        }
        if (!g->contiguousAtoms) {
            g->atoms.initialize<int>(*this, g->numAtomsPerMol, "reorderGroupAtoms");
            g->atoms.upload(mol.atoms);
        }
        if (g->numMolecules == 1) {
            g->singleMolOffset = mol.offsets[0];
        }
        else {
            g->offsets.initialize<int>(*this, g->numMolecules, "reorderGroupOffsets");
            g->offsets.upload(mol.offsets);
            g->molBins.initialize<uint2>(*this, g->numMolecules, "reorderMolBins");
            g->sorter = new CudaSort(*this, new ReorderSortTrait(), (unsigned int) g->numMolecules, true);
            int groupAtoms = g->numMolecules * g->numAtomsPerMol;
            if (groupAtoms > maxGroupAtoms)
                maxGroupAtoms = groupAtoms;
        }
        gpuMoleculeGroups.push_back(g);
    }
    if (maxGroupAtoms > 0) {
        if (!reorderPosqScratch.isInitialized()) {
            if (useDoublePrecision) {
                reorderPosqScratch.initialize<double4>(*this, maxGroupAtoms, "reorderPosqScratch");
                reorderVelmScratch.initialize<double4>(*this, maxGroupAtoms, "reorderVelmScratch");
            }
            else if (useMixedPrecision) {
                reorderPosqScratch.initialize<float4>(*this, maxGroupAtoms, "reorderPosqScratch");
                reorderPosqCorrScratch.initialize<float4>(*this, maxGroupAtoms, "reorderPosqCorrScratch");
                reorderVelmScratch.initialize<double4>(*this, maxGroupAtoms, "reorderVelmScratch");
            }
            else {
                reorderPosqScratch.initialize<float4>(*this, maxGroupAtoms, "reorderPosqScratch");
                reorderVelmScratch.initialize<float4>(*this, maxGroupAtoms, "reorderVelmScratch");
            }
            reorderAtomIndexScratch.initialize<int>(*this, maxGroupAtoms, "reorderAtomIndexScratch");
            reorderCellOffsetsScratch.initialize<int4>(*this, maxGroupAtoms, "reorderCellOffsetsScratch");
        }
        else if (reorderPosqScratch.getSize() < maxGroupAtoms) {
            reorderPosqScratch.resize(maxGroupAtoms);
            if (useMixedPrecision)
                reorderPosqCorrScratch.resize(maxGroupAtoms);
            reorderVelmScratch.resize(maxGroupAtoms);
            reorderAtomIndexScratch.resize(maxGroupAtoms);
            reorderCellOffsetsScratch.resize(maxGroupAtoms);
        }
    }
    gpuReorderInitialized = true;
}

bool CudaContext::tryGpuReorderAtoms() {
    if (moleculeGroups.empty() || numAtoms == 0)
        return false;
    forcesCleanForStepGraph = false;
    ContextSelector selector(*this);
    ensureDevicePosCellOffsetsUpToDate();
    if (!gpuReorderInitialized)
        initGpuReorder();
    double maxBox = max(max(periodicBoxVecX.x, periodicBoxVecY.y), periodicBoxVecZ.z);
    double maxCutoff = nonbonded->getMaxCutoffDistance();
    CUdeviceptr nullPtr = 0;
    int useDevBox = (useDeviceBox && deviceBoxDouble.isInitialized()) ? 1 : 0;
    CUdeviceptr devBoxPtr = (useDevBox ? deviceBoxDouble.getDevicePointer() : nullPtr);
    for (GpuMoleculeGroup* g : gpuMoleculeGroups) {
        CUdeviceptr atomsPtr = (g->contiguousAtoms ? nullPtr : g->atoms.getDevicePointer());
        if (g->numMolecules == 1) {
            int baseOffset = g->singleMolOffset;
            int numMolAtoms = g->numAtomsPerMol;
            int contiguous = g->contiguousAtoms;
            if (useMixedPrecision) {
                void* args[] = {&posq.getDevicePointer(), &posqCorrection.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(),
                        &baseOffset, &numMolAtoms, &contiguous, &atomsPtr,
                        &periodicBoxVecX, &periodicBoxVecY, &periodicBoxVecZ, &invPeriodicBoxSize,
                        &devBoxPtr, &useDevBox};
                executeKernel(wrapSingleMoleculeKernel, args, 256, 256);
            }
            else {
                void* args[] = {&posq.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(),
                        &baseOffset, &numMolAtoms, &contiguous, &atomsPtr,
                        &periodicBoxVecX, &periodicBoxVecY, &periodicBoxVecZ, &invPeriodicBoxSize,
                        &devBoxPtr, &useDevBox};
                executeKernel(wrapSingleMoleculeKernel, args, 256, 256);
            }
        }
        else {
            int numMolecules = g->numMolecules;
            int numMolAtoms = g->numAtomsPerMol;
            int contiguous = g->contiguousAtoms;
            int useHilbert = (numMolecules > 5000 || numMolAtoms > 8) ? 1 : 0;
            double binWidth = (useHilbert ? maxBox / 255.0 : 0.2 * maxCutoff);
            double invBinWidth = (binWidth > 0.0 ? 1.0 / binWidth : 1.0);
            int xbins = 1 + (int) (periodicBoxVecX.x * invBinWidth);
            int ybins = 1 + (int) (periodicBoxVecY.y * invBinWidth);
            if (useMixedPrecision) {
                void* binArgs[] = {&posq.getDevicePointer(), &posqCorrection.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(),
                        &g->offsets.getDevicePointer(), &numMolecules, &numMolAtoms, &contiguous, &atomsPtr,
                        &periodicBoxVecX, &periodicBoxVecY, &periodicBoxVecZ, &invPeriodicBoxSize,
                        &useHilbert, &invBinWidth, &xbins, &ybins, &g->molBins.getDevicePointer(),
                        &devBoxPtr, &useDevBox, &maxCutoff};
                executeKernel(computeMoleculeBinsKernel, binArgs, numMolecules, 256);
            }
            else {
                void* binArgs[] = {&posq.getDevicePointer(), &posCellOffsetsDevice.getDevicePointer(),
                        &g->offsets.getDevicePointer(), &numMolecules, &numMolAtoms, &contiguous, &atomsPtr,
                        &periodicBoxVecX, &periodicBoxVecY, &periodicBoxVecZ, &invPeriodicBoxSize,
                        &useHilbert, &invBinWidth, &xbins, &ybins, &g->molBins.getDevicePointer(),
                        &devBoxPtr, &useDevBox, &maxCutoff};
                executeKernel(computeMoleculeBinsKernel, binArgs, numMolecules, 256);
            }
            g->sorter->sort(g->molBins);
            int totalGroupAtoms = numMolecules * numMolAtoms;
            if (useMixedPrecision) {
                void* gatherArgs[] = {&posq.getDevicePointer(), &reorderPosqScratch.getDevicePointer(),
                        &posqCorrection.getDevicePointer(), &reorderPosqCorrScratch.getDevicePointer(),
                        &velm.getDevicePointer(), &reorderVelmScratch.getDevicePointer(),
                        &atomIndexDevice.getDevicePointer(), &reorderAtomIndexScratch.getDevicePointer(),
                        &posCellOffsetsDevice.getDevicePointer(), &reorderCellOffsetsScratch.getDevicePointer(),
                        &g->molBins.getDevicePointer(), &g->offsets.getDevicePointer(),
                        &numMolecules, &numMolAtoms, &contiguous, &atomsPtr};
                executeKernel(gatherGroupAtomsKernel, gatherArgs, totalGroupAtoms, 256);
                void* scatterArgs[] = {&posq.getDevicePointer(), &reorderPosqScratch.getDevicePointer(),
                        &posqCorrection.getDevicePointer(), &reorderPosqCorrScratch.getDevicePointer(),
                        &velm.getDevicePointer(), &reorderVelmScratch.getDevicePointer(),
                        &atomIndexDevice.getDevicePointer(), &reorderAtomIndexScratch.getDevicePointer(),
                        &posCellOffsetsDevice.getDevicePointer(), &reorderCellOffsetsScratch.getDevicePointer(),
                        &g->offsets.getDevicePointer(),
                        &numMolecules, &numMolAtoms, &contiguous, &atomsPtr};
                executeKernel(scatterGroupAtomsKernel, scatterArgs, totalGroupAtoms, 256);
            }
            else {
                void* gatherArgs[] = {&posq.getDevicePointer(), &reorderPosqScratch.getDevicePointer(),
                        &velm.getDevicePointer(), &reorderVelmScratch.getDevicePointer(),
                        &atomIndexDevice.getDevicePointer(), &reorderAtomIndexScratch.getDevicePointer(),
                        &posCellOffsetsDevice.getDevicePointer(), &reorderCellOffsetsScratch.getDevicePointer(),
                        &g->molBins.getDevicePointer(), &g->offsets.getDevicePointer(),
                        &numMolecules, &numMolAtoms, &contiguous, &atomsPtr};
                executeKernel(gatherGroupAtomsKernel, gatherArgs, totalGroupAtoms, 256);
                void* scatterArgs[] = {&posq.getDevicePointer(), &reorderPosqScratch.getDevicePointer(),
                        &velm.getDevicePointer(), &reorderVelmScratch.getDevicePointer(),
                        &atomIndexDevice.getDevicePointer(), &reorderAtomIndexScratch.getDevicePointer(),
                        &posCellOffsetsDevice.getDevicePointer(), &reorderCellOffsetsScratch.getDevicePointer(),
                        &g->offsets.getDevicePointer(),
                        &numMolecules, &numMolAtoms, &contiguous, &atomsPtr};
                executeKernel(scatterGroupAtomsKernel, scatterArgs, totalGroupAtoms, 256);
            }
        }
    }
    hostAtomIndexDirty = true;
    hostPosCellOffsetsDirty = true;
    devicePosCellOffsetsDirty = false;
    hasNonZeroCellOffsets = true;
    return true;
}
