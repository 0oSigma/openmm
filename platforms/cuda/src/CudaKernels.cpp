/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2008-2025 Stanford University and the Authors.      *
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

#include "CudaKernels.h"
#include "CudaForceInfo.h"
#include "openmm/Context.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "openmm/common/ContextSelector.h"
#include "CommonKernelSources.h"
#include "CudaBondedUtilities.h"
#include "CudaExpressionUtilities.h"
#include "CudaIntegrationUtilities.h"
#include "CudaNonbondedUtilities.h"
#include "CudaKernelSources.h"
#include "SimTKOpenMMRealType.h"
#include "SimTKOpenMMUtilities.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <mutex>
#include <set>
#include <assert.h>

using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result, prefix) \
    if (result != CUDA_SUCCESS) { \
        std::stringstream m; \
        m<<prefix<<": "<<CudaContext::getErrorString(result)<<" ("<<result<<")"<<" at "<<__FILE__<<":"<<__LINE__; \
        throw OpenMMException(m.str());\
    }

static void getCudaPmeParameters(CudaContext& cu, bool& usePmeQueue, bool& useFixedPointChargeSpreading) {
    usePmeQueue = (!cu.getPlatformData().disablePmeStream && !cu.getPlatformData().useCpuPme);
    useFixedPointChargeSpreading = cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces;
}

namespace {
static std::mutex earlyBondedMutex;
static std::set<const CudaCalcForcesAndEnergyKernel*> earlyBondedActive;
}

void CudaCalcForcesAndEnergyKernel::initialize(const System& system) {
}

void CudaCalcForcesAndEnergyKernel::beginComputation(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    cu.setForcesValid(true);
    ContextSelector selector(cu);
    if (!cu.isCapturingStepGraph())
        cu.markForcesNotCleanForStepGraph();
    cu.clearAutoclearBuffers(includeEnergy);
    cu.updateGlobalParamValues();
    for (auto computation : cu.getPreComputations())
        computation->computeForceAndEnergy(includeForces, includeEnergy, groups);
    bool launchBondedEarly = (bondedQueueInitialized && cu.isCapturingStepGraph() &&
                              cu.getNumAtoms() < 45000 &&
                              !includeEnergy && includeForces && cu.hasFastForce() &&
                              cu.getEnergyParamDerivNames().empty() &&
                              cu.getBondedUtilities().hasInteractionsForGroups(groups) &&
                              cu.getNonbondedUtilities().getUseCutoff());
    if (launchBondedEarly) {
        bondedStartEvent->enqueue();
        bondedStartEvent->queueWait(bondedQueue);
        cu.setCurrentQueue(bondedQueue);
        cu.getBondedUtilities().computeInteractions(groups, false);
        bondedDoneEvent->enqueue();
        cu.restoreDefaultQueue();
        std::lock_guard<std::mutex> lock(earlyBondedMutex);
        earlyBondedActive.insert(this);
    }
    CudaNonbondedUtilities& nb = cu.getNonbondedUtilities();
    if (!cu.isCapturingAnyGraph()) {
        cu.setComputeForceCount(cu.getComputeForceCount()+1);
        cu.clearForceNonGraphStep();
    }
    nb.prepareInteractions(groups, includeEnergy);
    map<string, double>& derivs = cu.getEnergyParamDerivWorkspace();
    for (auto& param : context.getParameters())
        derivs[param.first] = 0;
}

double CudaCalcForcesAndEnergyKernel::finishComputation(ContextImpl& context, bool includeForces, bool includeEnergy, int groups, bool& valid) {
    ContextSelector selector(cu);
    if (!bondedQueueInitialized && !cu.isCapturingAnyGraph() && cu.getPlatformData().contexts.size() == 1) {
        bondedQueueInitialized = true;
        bondedQueue = cu.createQueue();
        bondedStartEvent = cu.createEvent();
        bondedDoneEvent = cu.createEvent();
    }
    bool wasEarly = false;
    {
        std::lock_guard<std::mutex> lock(earlyBondedMutex);
        auto it = earlyBondedActive.find(this);
        if (it != earlyBondedActive.end()) {
            wasEarly = true;
            earlyBondedActive.erase(it);
        }
    }
    bool overlapBonded = (!wasEarly && bondedQueueInitialized && !includeEnergy && includeForces && cu.hasFastForce() &&
                          cu.getEnergyParamDerivNames().empty() &&
                          cu.getBondedUtilities().hasInteractionsForGroups(groups) &&
                          cu.getNonbondedUtilities().getUseCutoff());
    if (wasEarly) {
        cu.getNonbondedUtilities().computeInteractions(groups, includeForces, false);
        bondedDoneEvent->queueWait(cu.getCurrentQueue());
    }
    else if (overlapBonded) {
        bondedStartEvent->enqueue();
        bondedStartEvent->queueWait(bondedQueue);
        cu.setCurrentQueue(bondedQueue);
        cu.getBondedUtilities().computeInteractions(groups, false);
        bondedDoneEvent->enqueue();
        cu.restoreDefaultQueue();
        cu.getNonbondedUtilities().computeInteractions(groups, includeForces, false);
        bondedDoneEvent->queueWait(cu.getCurrentQueue());
    }
    else {
        cu.getBondedUtilities().computeInteractions(groups, includeEnergy);
        cu.getNonbondedUtilities().computeInteractions(groups, includeForces, includeEnergy);
    }
    double sum = 0.0;
    for (auto computation : cu.getPostComputations())
        sum += computation->computeForceAndEnergy(includeForces, includeEnergy, groups);
    if (includeForces && cu.hasFastForce() && (!cu.isCapturingStepGraph() || cu.getIntegrationUtilities().hasVirtualSites()) && !(cu.isCapturingForceEnergyGraph() && cu.isForceEnergyGraphSkipMerge()))
        cu.mergeFastAndPmeForce();
    cu.getIntegrationUtilities().distributeForcesFromVirtualSites();
    if (includeEnergy)
        sum += cu.reduceEnergy();
    if (!cu.getForcesValid())
        valid = false;
    return sum;
}

bool CudaCalcForcesAndEnergyKernel::supportsForceEnergyGraph() const {
    return cu.supportsForceEnergyGraph();
}

bool CudaCalcForcesAndEnergyKernel::hasValidForceEnergyGraph(int groups) const {
    return cu.hasValidForceEnergyGraph(groups, false);
}

bool CudaCalcForcesAndEnergyKernel::hasValidForceEnergyGraph(int groups, bool skipMerge) const {
    return cu.hasValidForceEnergyGraph(groups, skipMerge);
}

bool CudaCalcForcesAndEnergyKernel::beginForceEnergyGraphCapture(int groups) {
    return cu.beginForceEnergyGraphCapture(groups, false);
}

bool CudaCalcForcesAndEnergyKernel::beginForceEnergyGraphCapture(int groups, bool skipMerge) {
    return cu.beginForceEnergyGraphCapture(groups, skipMerge);
}

bool CudaCalcForcesAndEnergyKernel::endForceEnergyGraphCapture(double hostEnergy) {
    return cu.endForceEnergyGraphCapture(hostEnergy);
}

bool CudaCalcForcesAndEnergyKernel::launchForceEnergyGraphAsync(int slot, double& hostEnergyOut) {
    return cu.launchForceEnergyGraphAsync(slot, hostEnergyOut);
}

bool CudaCalcForcesAndEnergyKernel::finishBarostatForceEnergyAsync(double& initialEnergy, double& finalEnergy, double initialHostEnergy, double finalHostEnergy) {
    return cu.finishBarostatForceEnergyAsync(initialEnergy, finalEnergy, initialHostEnergy, finalHostEnergy);
}

void CudaCalcNonbondedForceKernel::initialize(const System& system, const NonbondedForce& force) {
    bool usePmeQueue, useFixedPointChargeSpreading;
    getCudaPmeParameters(cu, usePmeQueue, useFixedPointChargeSpreading);
    commonInitialize(system, force, usePmeQueue, false, useFixedPointChargeSpreading, cu.getPlatformData().useCpuPme, true);
}

void CudaCalcConstantPotentialForceKernel::initialize(const System& system, const ConstantPotentialForce& force) {
    bool usePmeQueue, useFixedPointChargeSpreading;
    getCudaPmeParameters(cu, usePmeQueue, useFixedPointChargeSpreading);
    commonInitialize(system, force, false, useFixedPointChargeSpreading);
}
