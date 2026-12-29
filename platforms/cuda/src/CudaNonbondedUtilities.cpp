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

#include "openmm/OpenMMException.h"
#include "CudaNonbondedUtilities.h"
#include "CudaArray.h"
#include "CudaContext.h"
#include "CudaKernelSources.h"
#include "CudaExpressionUtilities.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <set>
#include <utility>

using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result) \
    if (result != CUDA_SUCCESS) { \
        std::stringstream m; \
        m<<errorMessage<<": "<<context.getErrorString(result)<<" ("<<result<<")"<<" at "<<__FILE__<<":"<<__LINE__; \
        throw OpenMMException(m.str());\
    }


class CudaNonbondedUtilities::BlockSortTrait : public ComputeSortImpl::SortTrait {
public:
    BlockSortTrait() {}
    int getDataSize() const {return sizeof(int);}
    int getKeySize() const {return sizeof(int);}
    const char* getDataType() const {return "unsigned int";}
    const char* getKeyType() const {return "unsigned int";}
    const char* getMinKey() const {return "0";}
    const char* getMaxKey() const {return "0xFFFFFFFFu";}
    const char* getMaxValue() const {return "0xFFFFFFFFu";}
    const char* getSortKey() const {return "value";}
};

CudaNonbondedUtilities::CudaNonbondedUtilities(CudaContext& context) : context(context), useCutoff(false), usePeriodic(false), useNeighborList(false), anyExclusions(false), usePadding(true),
        pinnedCountBuffer(NULL), forceRebuildNeighborList(true), groupFlags(0), canUsePairList(true), useDeviceBox(false), useMortonTorus(false), useFastForce(false),
        hasEwaldTable(false), ewaldTableConflict(false), ewaldTableAlpha(0.0), ewaldTableCutoff(0.0), ewaldTableOne4piEps0(0.0), tilesAfterReorder(0),
        lastPeriodicBoxVecX(0, 0, 0), lastPeriodicBoxVecY(0, 0, 0), lastPeriodicBoxVecZ(0, 0, 0),
        hasCheckedInitialCount(false), pendingCountCheck(false), stepsSinceCountCheck(0), findWarpsPerBlock(1),
        forceTilesArgIdx(-1), forceAtomsArgIdx(-1), forcePairsArgIdx(-1), findTilesArgIdx(-1), findAtomsArgIdx(-1), findPairsArgIdx(-1) {
    // Decide how many thread blocks to use.

    string errorMessage = "Error initializing nonbonded utilities";
    int multiprocessors;
    CHECK_RESULT(cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, context.getDevice()));
    CHECK_RESULT(cuEventCreate(&downloadCountEvent, context.getEventFlags()));
    CHECK_RESULT(cuMemHostAlloc((void**) &pinnedCountBuffer, 2*sizeof(unsigned int), CU_MEMHOSTALLOC_PORTABLE));
    numMultiprocessors = multiprocessors;
    forceThreadBlockSize = (context.getComputeCapability() >= 8.0 ? 128 : (context.getComputeCapability() < 2.0 ? 128 : 256));
    numForceThreadBlocks = (forceThreadBlockSize == 128 ? 8*multiprocessors : 4*multiprocessors);
    
    // When building the neighbor list, we can optionally use large blocks (1024 atoms) to
    // accelerate the process.  This makes building the neighbor list faster, but it prevents
    // us from sorting atom blocks by size, which leads to a slightly less efficient neighbor
    // list.  We guess based on system size which will be faster.

    useLargeBlocks = (context.getNumAtoms() > 40000);
    setKernelSource(CudaKernelSources::nonbonded);
}

CudaNonbondedUtilities::~CudaNonbondedUtilities() {
    if (pinnedCountBuffer != NULL)
        cuMemFreeHost(pinnedCountBuffer);
    cuEventDestroy(downloadCountEvent);
}

void CudaNonbondedUtilities::addInteraction(bool usesCutoff, bool usesPeriodic, bool usesExclusions, double cutoffDistance,
        const vector<vector<int> >& exclusionList, const string& kernel, int forceGroup, bool useNeighborList, bool supportsPairList) {
    if (groupCutoff.size() > 0) {
        if (usesCutoff != useCutoff)
            throw OpenMMException("All Forces must agree on whether to use a cutoff");
        if (usesPeriodic != usePeriodic)
            throw OpenMMException("All Forces must agree on whether to use periodic boundary conditions");
        if (usesCutoff && groupCutoff.find(forceGroup) != groupCutoff.end() && groupCutoff[forceGroup] != cutoffDistance)
            throw OpenMMException("All Forces in a single force group must use the same cutoff distance");
    }
    if (usesExclusions)
        requestExclusions(exclusionList);
    useCutoff = usesCutoff;
    usePeriodic = usesPeriodic;
    this->useNeighborList |= (useNeighborList && useCutoff);
    groupCutoff[forceGroup] = cutoffDistance;
    groupFlags |= 1<<forceGroup;
    canUsePairList &= supportsPairList;
    if (kernel.size() > 0) {
        if (groupKernelSource.find(forceGroup) == groupKernelSource.end())
            groupKernelSource[forceGroup] = "";
        map<string, string> replacements;
        replacements["CUTOFF"] = "CUTOFF_"+context.intToString(forceGroup);
        replacements["CUTOFF_SQUARED"] = "CUTOFF_"+context.intToString(forceGroup)+"_SQUARED";
        groupKernelSource[forceGroup] += context.replaceStrings(kernel, replacements)+"\n";
        groupInteractionCount[forceGroup]++;
    }
}

void CudaNonbondedUtilities::addParameter(ComputeParameterInfo parameter) {
    parameters.push_back(parameter);
}

void CudaNonbondedUtilities::addArgument(ComputeParameterInfo parameter) {
    arguments.push_back(parameter);
}

string CudaNonbondedUtilities::addEnergyParameterDerivative(const string& param) {
    // See if the parameter has already been added.
    
    int index;
    for (index = 0; index < energyParameterDerivatives.size(); index++)
        if (param == energyParameterDerivatives[index])
            break;
    if (index == energyParameterDerivatives.size())
        energyParameterDerivatives.push_back(param);
    context.addEnergyParameterDerivative(param);
    return string("energyParamDeriv")+context.intToString(index);
}

void CudaNonbondedUtilities::requestExclusions(const vector<vector<int> >& exclusionList) {
    if (anyExclusions) {
        bool sameExclusions = (exclusionList.size() == atomExclusions.size());
        for (int i = 0; i < (int) exclusionList.size() && sameExclusions; i++) {
             if (exclusionList[i].size() != atomExclusions[i].size())
                 sameExclusions = false;
            set<int> expectedExclusions;
            expectedExclusions.insert(atomExclusions[i].begin(), atomExclusions[i].end());
            for (int j = 0; j < (int) exclusionList[i].size(); j++)
                if (expectedExclusions.find(exclusionList[i][j]) == expectedExclusions.end())
                     sameExclusions = false;
        }
        if (!sameExclusions)
            throw OpenMMException("All Forces must have identical exceptions");
    }
    else {
        atomExclusions = exclusionList;
        anyExclusions = true;
    }
}

static bool compareInt2(int2 a, int2 b) {
    return ((a.y < b.y) || (a.y == b.y && a.x < b.x));
}

void CudaNonbondedUtilities::initialize(const System& system) {
    string errorMessage = "Error initializing nonbonded utilities";    
    if (atomExclusions.size() == 0) {
        // No exclusions were specifically requested, so just mark every atom as not interacting with itself.
        
        atomExclusions.resize(context.getNumAtoms());
        for (int i = 0; i < (int) atomExclusions.size(); i++)
            atomExclusions[i].push_back(i);
    }

    // Create the list of tiles.

    numAtoms = context.getNumAtoms();
    int numAtomBlocks = context.getNumAtomBlocks();
    int numContexts = context.getPlatformData().contexts.size();
    setAtomBlockRange(context.getContextIndex()/(double) numContexts, (context.getContextIndex()+1)/(double) numContexts);

    // Build a list of tiles that contain exclusions.

    set<pair<int, int> > tilesWithExclusions;
    for (int atom1 = 0; atom1 < (int) atomExclusions.size(); ++atom1) {
        int x = atom1/CudaContext::TileSize;
        for (int j = 0; j < (int) atomExclusions[atom1].size(); ++j) {
            int atom2 = atomExclusions[atom1][j];
            int y = atom2/CudaContext::TileSize;
            tilesWithExclusions.insert(make_pair(max(x, y), min(x, y)));
        }
    }
    vector<int2> exclusionTilesVec;
    for (set<pair<int, int> >::const_iterator iter = tilesWithExclusions.begin(); iter != tilesWithExclusions.end(); ++iter)
        exclusionTilesVec.push_back(make_int2(iter->first, iter->second));
    sort(exclusionTilesVec.begin(), exclusionTilesVec.end(), compareInt2);
    exclusionTiles.initialize<int2>(context, exclusionTilesVec.size(), "exclusionTiles");
    exclusionTiles.upload(exclusionTilesVec);
    map<pair<int, int>, int> exclusionTileMap;
    for (int i = 0; i < (int) exclusionTilesVec.size(); i++) {
        int2 tile = exclusionTilesVec[i];
        exclusionTileMap[make_pair(tile.x, tile.y)] = i;
    }
    vector<vector<int> > exclusionBlocksForBlock(numAtomBlocks);
    for (set<pair<int, int> >::const_iterator iter = tilesWithExclusions.begin(); iter != tilesWithExclusions.end(); ++iter) {
        exclusionBlocksForBlock[iter->first].push_back(iter->second);
        if (iter->first != iter->second)
            exclusionBlocksForBlock[iter->second].push_back(iter->first);
    }
    vector<unsigned int> exclusionRowIndicesVec(numAtomBlocks+1, 0);
    vector<unsigned int> exclusionIndicesVec;
    for (int i = 0; i < numAtomBlocks; i++) {
        exclusionIndicesVec.insert(exclusionIndicesVec.end(), exclusionBlocksForBlock[i].begin(), exclusionBlocksForBlock[i].end());
        exclusionRowIndicesVec[i+1] = exclusionIndicesVec.size();
    }
    maxExclusions = 0;
    for (int i = 0; i < (int) exclusionBlocksForBlock.size(); i++)
        maxExclusions = (maxExclusions > exclusionBlocksForBlock[i].size() ? maxExclusions : exclusionBlocksForBlock[i].size());
    exclusionIndices.initialize<unsigned int>(context, exclusionIndicesVec.size(), "exclusionIndices");
    exclusionRowIndices.initialize<unsigned int>(context, exclusionRowIndicesVec.size(), "exclusionRowIndices");
    exclusionIndices.upload(exclusionIndicesVec);
    exclusionRowIndices.upload(exclusionRowIndicesVec);

    // Record the exclusion data.

    exclusions.initialize<tileflags>(context, tilesWithExclusions.size()*CudaContext::TileSize, "exclusions");
    tileflags allFlags = (tileflags) -1;
    vector<tileflags> exclusionVec(exclusions.getSize(), allFlags);
    for (int atom1 = 0; atom1 < (int) atomExclusions.size(); ++atom1) {
        int x = atom1/CudaContext::TileSize;
        int offset1 = atom1-x*CudaContext::TileSize;
        for (int j = 0; j < (int) atomExclusions[atom1].size(); ++j) {
            int atom2 = atomExclusions[atom1][j];
            int y = atom2/CudaContext::TileSize;
            int offset2 = atom2-y*CudaContext::TileSize;
            if (x > y) {
                int index = exclusionTileMap[make_pair(x, y)]*CudaContext::TileSize;
                exclusionVec[index+offset1] &= allFlags-(1<<offset2);
            }
            else {
                int index = exclusionTileMap[make_pair(y, x)]*CudaContext::TileSize;
                exclusionVec[index+offset2] &= allFlags-(1<<offset1);
            }
        }
    }
    atomExclusions.clear(); // We won't use this again, so free the memory it used
    exclusions.upload(exclusionVec);

    // Create data structures for the neighbor list.

    maxCutoff = getMaxCutoffDistance();
    useDeviceBox = (context.hasDeviceBoxFloat() && kernelSource == CudaKernelSources::nonbonded);
    bool onlyStandardNonbonded = !groupKernelSource.empty();
    for (const auto& entry : groupKernelSource) {
        if (groupInteractionCount[entry.first] != 1 || entry.second.find("SKIP_LJ_INTERACTION") == string::npos)
            onlyStandardNonbonded = false;
    }
    useFastForce = (context.hasFastForce() && kernelSource == CudaKernelSources::nonbonded && useNeighborList && onlyStandardNonbonded);
    useMortonTorus = (useCutoff && usePeriodic && !context.getBoxIsTriclinic() && !context.getUseDoublePrecision() && context.getPlatformData().contexts.size() == 1 && numAtomBlocks <= 65000);
    findWarpsPerBlock = (useCutoff && context.getPlatformData().contexts.size() == 1)
        ? (numAtomBlocks <= 1024 ? 4 : (numAtomBlocks <= 4096 ? 2 : 1))
        : 1;
    if (useCutoff) {
        // Select a size for the arrays that hold the neighbor list.  We have to make a fairly
        // arbitrary guess, but if this turns out to be too small we'll increase it later.

        maxTiles = 120*numAtomBlocks;
        if (maxTiles > numTiles)
            maxTiles = numTiles;
        if (maxTiles < 1)
            maxTiles = 1;
        maxSinglePairs = 25*numAtoms;
        interactingTiles.initialize<int>(context, maxTiles, "interactingTiles");
        interactingAtoms.initialize<int>(context, CudaContext::TileSize*maxTiles, "interactingAtoms");
        interactionCount.initialize<unsigned int>(context, 2, "interactionCount");
        singlePairs.initialize<int2>(context, maxSinglePairs, "singlePairs");
        int elementSize = (context.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
        blockCenter.initialize(context, numAtomBlocks, 4*elementSize, "blockCenter");
        blockBoundingBox.initialize(context, numAtomBlocks, 4*elementSize, "blockBoundingBox");
        sortedBlocks.initialize<unsigned int>(context, numAtomBlocks, "sortedBlocks");
        sortedBlockCenter.initialize(context, numAtomBlocks+1, 4*elementSize, "sortedBlockCenter");
        sortedBlockBoundingBox.initialize(context, numAtomBlocks+1, 4*elementSize, "sortedBlockBoundingBox");
        numBlockSizes = min((context.getNumAtomBlocks()+7)/8, context.getNumThreadBlocks());
        blockSizeRange.initialize(context, numBlockSizes, 2*elementSize, "blockSizeRange");
        int largeBlockArraySize = max(numAtomBlocks, 512);
        largeBlockCenter.initialize(context, largeBlockArraySize, 4*elementSize, "largeBlockCenter");
        largeBlockBoundingBox.initialize(context, largeBlockArraySize, 4*elementSize, "largeBlockBoundingBox");
        oldPositions.initialize(context, numAtoms, 4*elementSize, "oldPositions");
        rebuildNeighborList.initialize<int>(context, 1, "rebuildNeighborList");
        context.addAutoclearBuffer(rebuildNeighborList);
        vector<unsigned int> count(2, 0);
        interactionCount.upload(count);
        rebuildNeighborList.upload(&count[0]);
        if (useDeviceBox) {
            lastNLBox.initialize<float4>(context, 1, "lastNLBox");
            float4 zeroBox = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            lastNLBox.upload(&zeroBox);
        }
        if (!context.getUseDoublePrecision()) {
            maxDisp.initialize<unsigned long long>(context, 1, "maxDisp");
            context.addAutoclearBuffer(maxDisp);
            unsigned long long zeroDisp = 0ULL;
            maxDisp.upload(&zeroDisp);
        }
        if (useMortonTorus) {
            numCompactBlocks.initialize<int>(context, 513, "numCompactBlocks");
            vector<int> zeroOffsets(513, 0);
            numCompactBlocks.upload(zeroOffsets);
        }
    }

    // Record arguments for kernels.

    forceArgs.push_back(&context.getRawLongForceBuffer().getDevicePointer());
    if (useFastForce) {
        forceArgs.push_back(&context.getFastForceCuda().getDevicePointer());
        forceArgs.push_back(&context.getLongForceDirtyCuda().getDevicePointer());
    }
    forceArgs.push_back(&context.getEnergyBuffer().getDevicePointer());
    forceArgs.push_back(&context.getPosq().getDevicePointer());
    forceArgs.push_back(&exclusions.getDevicePointer());
    forceArgs.push_back(&exclusionTiles.getDevicePointer());
    forceArgs.push_back(&startTileIndex);
    forceArgs.push_back(&numTiles);
    if (useCutoff) {
        forceTilesArgIdx = (int) forceArgs.size();
        forceArgs.push_back(&interactingTiles.getDevicePointer());
        forceArgs.push_back(&interactionCount.getDevicePointer());
        if (useDeviceBox) {
            forceArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            forceArgs.push_back(&lastNLBox.getDevicePointer());
        }
        else {
            forceArgs.push_back(context.getPeriodicBoxSizePointer());
            forceArgs.push_back(context.getInvPeriodicBoxSizePointer());
            forceArgs.push_back(context.getPeriodicBoxVecXPointer());
            forceArgs.push_back(context.getPeriodicBoxVecYPointer());
            forceArgs.push_back(context.getPeriodicBoxVecZPointer());
        }
        forceArgs.push_back(&maxTiles);
        forceArgs.push_back(&blockCenter.getDevicePointer());
        forceArgs.push_back(&blockBoundingBox.getDevicePointer());
        forceAtomsArgIdx = (int) forceArgs.size();
        forceArgs.push_back(&interactingAtoms.getDevicePointer());
        forceArgs.push_back(&maxSinglePairs);
        forcePairsArgIdx = (int) forceArgs.size();
        forceArgs.push_back(&singlePairs.getDevicePointer());
    }
    hasInitializedParams = false;
    paramStartIndex = forceArgs.size();
    for (int i = 0; i < parameters.size()+arguments.size(); i++)
        forceArgs.push_back(NULL);
    if (energyParameterDerivatives.size() > 0)
        forceArgs.push_back(&context.getEnergyParamDerivBuffer().getDevicePointer());
    if (useCutoff) {
        checkDisplacementArgs.push_back(&context.getPosq().getDevicePointer());
        checkDisplacementArgs.push_back(&oldPositions.getDevicePointer());
        checkDisplacementArgs.push_back(&interactionCount.getDevicePointer());
        checkDisplacementArgs.push_back(&rebuildNeighborList.getDevicePointer());
        checkDisplacementArgs.push_back(&forceRebuildNeighborList);
        if (useDeviceBox) {
            checkDisplacementArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            checkDisplacementArgs.push_back(&lastNLBox.getDevicePointer());
        }
        if (!context.getUseDoublePrecision())
            checkDisplacementArgs.push_back(&maxDisp.getDevicePointer());
        findBlockBoundsArgs.push_back(&numAtoms);
        if (useDeviceBox) {
            findBlockBoundsArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            findBlockBoundsArgs.push_back(&lastNLBox.getDevicePointer());
        }
        else {
            findBlockBoundsArgs.push_back(context.getPeriodicBoxSizePointer());
            findBlockBoundsArgs.push_back(context.getInvPeriodicBoxSizePointer());
            findBlockBoundsArgs.push_back(context.getPeriodicBoxVecXPointer());
            findBlockBoundsArgs.push_back(context.getPeriodicBoxVecYPointer());
            findBlockBoundsArgs.push_back(context.getPeriodicBoxVecZPointer());
        }
        findBlockBoundsArgs.push_back(&context.getPosq().getDevicePointer());
        findBlockBoundsArgs.push_back(&blockCenter.getDevicePointer());
        findBlockBoundsArgs.push_back(&blockBoundingBox.getDevicePointer());
        findBlockBoundsArgs.push_back(&rebuildNeighborList.getDevicePointer());
        findBlockBoundsArgs.push_back(&blockSizeRange.getDevicePointer());
        if (!context.getUseDoublePrecision()) {
            findBlockBoundsArgs.push_back(&interactionCount.getDevicePointer());
            findBlockBoundsArgs.push_back(&maxDisp.getDevicePointer());
        }
        computeSortKeysArgs.push_back(&blockBoundingBox.getDevicePointer());
        computeSortKeysArgs.push_back(&sortedBlocks.getDevicePointer());
        computeSortKeysArgs.push_back(&blockSizeRange.getDevicePointer());
        computeSortKeysArgs.push_back(&numBlockSizes);
        computeSortKeysArgs.push_back(&rebuildNeighborList.getDevicePointer());
        if (useMortonTorus) {
            computeSortKeysArgs.push_back(&blockCenter.getDevicePointer());
            if (useDeviceBox)
                computeSortKeysArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            else
                computeSortKeysArgs.push_back(context.getInvPeriodicBoxSizePointer());
            computeSortKeysArgs.push_back(&numCompactBlocks.getDevicePointer());
        }
        sortBoxDataArgs.push_back(&sortedBlocks.getDevicePointer());
        sortBoxDataArgs.push_back(&blockCenter.getDevicePointer());
        sortBoxDataArgs.push_back(&blockBoundingBox.getDevicePointer());
        sortBoxDataArgs.push_back(&sortedBlockCenter.getDevicePointer());
        sortBoxDataArgs.push_back(&sortedBlockBoundingBox.getDevicePointer());
        if (useLargeBlocks || useMortonTorus) {
            sortBoxDataArgs.push_back(&largeBlockCenter.getDevicePointer());
            sortBoxDataArgs.push_back(&largeBlockBoundingBox.getDevicePointer());
            if (useDeviceBox) {
                sortBoxDataArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            }
            else {
                sortBoxDataArgs.push_back(context.getPeriodicBoxSizePointer());
                sortBoxDataArgs.push_back(context.getInvPeriodicBoxSizePointer());
                sortBoxDataArgs.push_back(context.getPeriodicBoxVecXPointer());
                sortBoxDataArgs.push_back(context.getPeriodicBoxVecYPointer());
                sortBoxDataArgs.push_back(context.getPeriodicBoxVecZPointer());
            }
        }
        sortBoxDataArgs.push_back(&context.getPosq().getDevicePointer());
        sortBoxDataArgs.push_back(&oldPositions.getDevicePointer());
        sortBoxDataArgs.push_back(&interactionCount.getDevicePointer());
        sortBoxDataArgs.push_back(&rebuildNeighborList.getDevicePointer());
        sortBoxDataArgs.push_back(&forceRebuildNeighborList);
        if (useMortonTorus)
            sortBoxDataArgs.push_back(&numCompactBlocks.getDevicePointer());
        if (useDeviceBox) {
            findInteractingBlocksArgs.push_back(&context.getDeviceBoxFloatCuda().getDevicePointer());
            findInteractingBlocksArgs.push_back(&lastNLBox.getDevicePointer());
        }
        else {
            findInteractingBlocksArgs.push_back(context.getPeriodicBoxSizePointer());
            findInteractingBlocksArgs.push_back(context.getInvPeriodicBoxSizePointer());
            findInteractingBlocksArgs.push_back(context.getPeriodicBoxVecXPointer());
            findInteractingBlocksArgs.push_back(context.getPeriodicBoxVecYPointer());
            findInteractingBlocksArgs.push_back(context.getPeriodicBoxVecZPointer());
        }
        findInteractingBlocksArgs.push_back(&interactionCount.getDevicePointer());
        findTilesArgIdx = (int) findInteractingBlocksArgs.size();
        findInteractingBlocksArgs.push_back(&interactingTiles.getDevicePointer());
        findAtomsArgIdx = (int) findInteractingBlocksArgs.size();
        findInteractingBlocksArgs.push_back(&interactingAtoms.getDevicePointer());
        findPairsArgIdx = (int) findInteractingBlocksArgs.size();
        findInteractingBlocksArgs.push_back(&singlePairs.getDevicePointer());
        findInteractingBlocksArgs.push_back(&context.getPosq().getDevicePointer());
        findInteractingBlocksArgs.push_back(&maxTiles);
        findInteractingBlocksArgs.push_back(&maxSinglePairs);
        findInteractingBlocksArgs.push_back(&startBlockIndex);
        findInteractingBlocksArgs.push_back(&numBlocks);
        findInteractingBlocksArgs.push_back(&sortedBlocks.getDevicePointer());
        findInteractingBlocksArgs.push_back(&sortedBlockCenter.getDevicePointer());
        findInteractingBlocksArgs.push_back(&sortedBlockBoundingBox.getDevicePointer());
        if (useLargeBlocks || useMortonTorus) {
            findInteractingBlocksArgs.push_back(&largeBlockCenter.getDevicePointer());
            findInteractingBlocksArgs.push_back(&largeBlockBoundingBox.getDevicePointer());
        }
        findInteractingBlocksArgs.push_back(&exclusionIndices.getDevicePointer());
        findInteractingBlocksArgs.push_back(&exclusionRowIndices.getDevicePointer());
        findInteractingBlocksArgs.push_back(&oldPositions.getDevicePointer());
        findInteractingBlocksArgs.push_back(&rebuildNeighborList.getDevicePointer());
        if (useMortonTorus)
            findInteractingBlocksArgs.push_back(&numCompactBlocks.getDevicePointer());
    }
}

double CudaNonbondedUtilities::getMaxCutoffDistance() {
    double cutoff = 0.0;
    for (map<int, double>::const_iterator iter = groupCutoff.begin(); iter != groupCutoff.end(); ++iter)
        cutoff = max(cutoff, iter->second);
    return cutoff;
}

double CudaNonbondedUtilities::padCutoff(double cutoff) {
    double padding = (usePadding ? 0.18*cutoff : 0.0);
    return cutoff+padding;
}

void CudaNonbondedUtilities::setEwaldForceTable(double alpha, double cutoff, double one4piEps0) {
    if (!hasEwaldTable) {
        hasEwaldTable = true;
        ewaldTableAlpha = alpha;
        ewaldTableCutoff = cutoff;
        ewaldTableOne4piEps0 = one4piEps0;
    }
    else if (alpha != ewaldTableAlpha || cutoff != ewaldTableCutoff || one4piEps0 != ewaldTableOne4piEps0) {
        ewaldTableConflict = true;
    }
}

bool CudaNonbondedUtilities::isBoxSizeValid() const {
    if (!useCutoff || !usePeriodic)
        return true;
    if (context.isHostBoxDirty())
        return true;
    double4 box = context.getPeriodicBoxSize();
    double minAllowedSize = 1.999999*maxCutoff;
    return (box.x >= minAllowedSize && box.y >= minAllowedSize && box.z >= minAllowedSize);
}

void CudaNonbondedUtilities::prepareInteractions(int forceGroups) {
    prepareInteractions(forceGroups, true);
}

void CudaNonbondedUtilities::prepareInteractions(int forceGroups, bool checkCount) {
    if ((forceGroups&groupFlags) == 0)
        return;
    if (groupKernels.find(forceGroups) == groupKernels.end())
        createKernelsForGroups(forceGroups);
    KernelSet& kernels = groupKernels[forceGroups];
    if (useCutoff && usePeriodic) {
        double4 box = context.getPeriodicBoxSize();
        double minAllowedSize = 1.999999*maxCutoff;
        if (box.x < minAllowedSize || box.y < minAllowedSize || box.z < minAllowedSize)
            throw OpenMMException("The periodic box size has decreased to less than twice the nonbonded cutoff.");
        if (!useDeviceBox) {
            if (context.isCapturingAnyGraph())
                context.markStepGraphBoxDependent();
            Vec3 vx, vy, vz;
            context.getPeriodicBoxVectors(vx, vy, vz);
            if (vx != lastPeriodicBoxVecX || vy != lastPeriodicBoxVecY || vz != lastPeriodicBoxVecZ) {
                forceRebuildNeighborList = true;
                lastPeriodicBoxVecX = vx;
                lastPeriodicBoxVecY = vy;
                lastPeriodicBoxVecZ = vz;
            }
        }
    }
    if (!useNeighborList)
        return;
    if (numTiles == 0)
        return;
    if (context.getAtomsWereReordered())
        forceRebuildNeighborList = true;

    // Compute the neighbor list only if atoms moved past half the padding or a rebuild is forced.

    context.executeKernel(kernels.checkDisplacementKernel, &checkDisplacementArgs[0], context.getNumAtoms(), 256);
    context.executeKernel(kernels.findBlockBoundsKernel, &findBlockBoundsArgs[0], context.getNumAtomBlocks()*32, 256);
    context.executeKernel(kernels.computeSortKeysKernel, &computeSortKeysArgs[0], 512, 512);
    context.executeKernel(kernels.sortBoxDataKernel, &sortBoxDataArgs[0], max(context.getNumAtomBlocks(), 512), 256);
    context.executeKernel(kernels.findInteractingBlocksKernel, &findInteractingBlocksArgs[0], context.getNumAtomBlocks()*findWarpsPerBlock*32, 128);
    if (context.isCapturingAnyGraph()) {
        pendingCountCheck = false;
        return;
    }
    bool shouldCheckCount = (checkCount || forceRebuildNeighborList || !hasCheckedInitialCount || stepsSinceCountCheck >= 25);
    forceRebuildNeighborList = false;
    pendingCountCheck = shouldCheckCount;
    if (pendingCountCheck) {
        interactionCount.download(pinnedCountBuffer, false);
        cuEventRecord(downloadCountEvent, context.getCurrentStream());
        stepsSinceCountCheck = 0;
    }
    else {
        stepsSinceCountCheck++;
    }
}

void CudaNonbondedUtilities::initParamArgs() {
    int index = paramStartIndex;
    for (ComputeParameterInfo& param : parameters)
        forceArgs[index++] = &context.unwrap(param.getArray()).getDevicePointer();
    for (ComputeParameterInfo& arg : arguments)
        forceArgs[index++] = &context.unwrap(arg.getArray()).getDevicePointer();
    hasInitializedParams = true;
}

void CudaNonbondedUtilities::computeInteractions(int forceGroups, bool includeForces, bool includeEnergy) {
    if ((forceGroups&groupFlags) == 0)
        return;
    KernelSet& kernels = groupKernels[forceGroups];
    if (kernels.hasForces && (includeForces || includeEnergy)) {
        if (useCutoff && usePeriodic && !useDeviceBox && context.isCapturingAnyGraph())
            context.markStepGraphBoxDependent();
        CUfunction& kernel = (includeForces ? (includeEnergy ? kernels.forceEnergyKernel : kernels.forceKernel) : kernels.energyKernel);
        int& gridBlocks = (includeForces ? (includeEnergy ? kernels.forceEnergyGridBlocks : kernels.forceGridBlocks) : kernels.energyGridBlocks);
        if (kernel == NULL) {
            kernel = createInteractionKernel(kernels.source, parameters, arguments, true, true, forceGroups, includeForces, includeEnergy);
            int maxActive = 0;
            if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&maxActive, kernel, forceThreadBlockSize, 0) == CUDA_SUCCESS && maxActive > 0)
                gridBlocks = min(maxActive * numMultiprocessors, numForceThreadBlocks);
            else
                gridBlocks = numForceThreadBlocks;
        }
        if (!hasInitializedParams)
            initParamArgs();
        CUresult launchResult = cuLaunchKernel(kernel, gridBlocks, 1, 1, forceThreadBlockSize, 1, 1, 0, context.getCurrentStream(), &forceArgs[0], NULL);
        if (launchResult != CUDA_SUCCESS) {
            stringstream str;
            str << "Error invoking nonbonded kernel: " << CudaContext::getErrorString(launchResult) << " (" << launchResult << ")";
            throw OpenMMException(str.str());
        }
    }
    if (useNeighborList && numTiles > 0 && pendingCountCheck) {
        pendingCountCheck = false;
        cuEventSynchronize(downloadCountEvent);
        hasCheckedInitialCount = true;
        updateNeighborListSize();
    }
}

bool CudaNonbondedUtilities::updateNeighborListSize() {
    if (!useCutoff)
        return false;
    if (context.getStepsSinceReorder() == 0 || tilesAfterReorder == 0)
        tilesAfterReorder = pinnedCountBuffer[0];
    else if (context.getStepsSinceReorder() > 25 && pinnedCountBuffer[0] > 1.25*tilesAfterReorder)
        context.forceReorder();
    bool overflowed = (pinnedCountBuffer[0] > maxTiles || pinnedCountBuffer[1] > maxSinglePairs);
    unsigned int numBlocks = context.getNumAtomBlocks();
    long long totalTiles = numBlocks*((long long)numBlocks+1)/2;
    bool growTiles = (pinnedCountBuffer[0] > maxTiles || (maxTiles < totalTiles && pinnedCountBuffer[0] > (unsigned int)(0.70*maxTiles)));
    bool growPairs = (pinnedCountBuffer[1] > maxSinglePairs || pinnedCountBuffer[1] > (unsigned int)(0.60*maxSinglePairs));
    if (!growTiles && !growPairs)
        return false;

    // Make the arrays bigger with generous headroom so steady-state steps never overflow.

    if (growTiles) {
        long long desired = (long long)(2.5*pinnedCountBuffer[0]);
        if (desired > totalTiles)
            desired = totalTiles;
        maxTiles = (unsigned int) max(desired, (long long)maxTiles + 1);
        if (maxTiles > totalTiles)
            maxTiles = (unsigned int) totalTiles;
        interactingTiles.resize(maxTiles);
        interactingAtoms.resize(CudaContext::TileSize*(size_t) maxTiles);
        if (forceArgs.size() > 0 && forceTilesArgIdx >= 0)
            forceArgs[forceTilesArgIdx] = &interactingTiles.getDevicePointer();
        if (findTilesArgIdx >= 0)
            findInteractingBlocksArgs[findTilesArgIdx] = &interactingTiles.getDevicePointer();
        if (forceArgs.size() > 0 && forceAtomsArgIdx >= 0)
            forceArgs[forceAtomsArgIdx] = &interactingAtoms.getDevicePointer();
        if (findAtomsArgIdx >= 0)
            findInteractingBlocksArgs[findAtomsArgIdx] = &interactingAtoms.getDevicePointer();
    }
    if (growPairs) {
        maxSinglePairs = max((unsigned int)(3.0*pinnedCountBuffer[1]), maxSinglePairs + 1);
        singlePairs.resize(maxSinglePairs);
        if (forceArgs.size() > 0 && forcePairsArgIdx >= 0)
            forceArgs[forcePairsArgIdx] = &singlePairs.getDevicePointer();
        if (findPairsArgIdx >= 0)
            findInteractingBlocksArgs[findPairsArgIdx] = &singlePairs.getDevicePointer();
    }
    forceRebuildNeighborList = true;
    context.invalidateStepGraph();
    if (overflowed)
        context.setForcesValid(false);
    return overflowed;
}

void CudaNonbondedUtilities::enqueueCountDownload(unsigned int* dst) {
    if (!useNeighborList || numTiles == 0)
        return;
    interactionCount.download(dst, false);
}

bool CudaNonbondedUtilities::checkDownloadedCounts(const unsigned int* count0, const unsigned int* count1) {
    if (!useNeighborList || numTiles == 0)
        return true;
    bool overflow0 = (count0[0] > maxTiles || count0[1] > maxSinglePairs);
    bool overflow1 = (count1[0] > maxTiles || count1[1] > maxSinglePairs);
    if (overflow0 || overflow1) {
        pinnedCountBuffer[0] = max(count0[0], count1[0]);
        pinnedCountBuffer[1] = max(count0[1], count1[1]);
        hasCheckedInitialCount = true;
        stepsSinceCountCheck = 0;
        updateNeighborListSize();
        return false;
    }
    pinnedCountBuffer[0] = count1[0];
    pinnedCountBuffer[1] = count1[1];
    hasCheckedInitialCount = true;
    stepsSinceCountCheck = 0;
    updateNeighborListSize();
    return true;
}

bool CudaNonbondedUtilities::hasSafeAsyncHeadroom() const {
    if (!useNeighborList || numTiles == 0)
        return false;
    if (!hasCheckedInitialCount || forceRebuildNeighborList)
        return false;
    unsigned int numBlocks = context.getNumAtomBlocks();
    unsigned long long totalTiles = (unsigned long long)numBlocks * ((unsigned long long)numBlocks + 1ULL) / 2ULL;
    bool tilesOk = ((unsigned long long)maxTiles >= totalTiles || (unsigned long long)pinnedCountBuffer[0] * 10ULL <= (unsigned long long)maxTiles * 7ULL);
    bool pairsOk = ((unsigned long long)pinnedCountBuffer[1] * 10ULL <= (unsigned long long)maxSinglePairs * 6ULL);
    return (tilesOk && pairsOk);
}

bool CudaNonbondedUtilities::updateFromAsyncCounts(unsigned int tiles, unsigned int pairs) {
    if (!useNeighborList || numTiles == 0)
        return true;
    pinnedCountBuffer[0] = tiles;
    pinnedCountBuffer[1] = pairs;
    hasCheckedInitialCount = true;
    stepsSinceCountCheck = 0;
    bool overflowed = updateNeighborListSize();
    return (!overflowed && !forceRebuildNeighborList);
}

void CudaNonbondedUtilities::setUsePadding(bool padding) {
    usePadding = padding;
}

void CudaNonbondedUtilities::setAtomBlockRange(double startFraction, double endFraction) {
    int numAtomBlocks = context.getNumAtomBlocks();
    startBlockIndex = (int) (startFraction*numAtomBlocks);
    numBlocks = (int) (endFraction*numAtomBlocks)-startBlockIndex;
    long long totalTiles = context.getNumAtomBlocks()*((long long)context.getNumAtomBlocks()+1)/2;
    startTileIndex = (int) (startFraction*totalTiles);
    numTiles = (long long) (endFraction*totalTiles)-startTileIndex;
    forceRebuildNeighborList = true;
}

void CudaNonbondedUtilities::createKernelsForGroups(int groups) {
    KernelSet kernels;
    string source;
    for (int i = 0; i < 32; i++) {
        if ((groups&(1<<i)) != 0) {
            source += groupKernelSource[i];
        }
    }
    kernels.hasForces = (source.size() > 0);
    kernels.source = source;
    kernels.forceKernel = kernels.energyKernel = kernels.forceEnergyKernel = NULL;
    kernels.forceGridBlocks = kernels.energyGridBlocks = kernels.forceEnergyGridBlocks = 0;
    if (useCutoff) {
        double paddedCutoff = padCutoff(maxCutoff);
        map<string, string> defines;
        defines["TILE_SIZE"] = context.intToString(CudaContext::TileSize);
        defines["NUM_BLOCKS"] = context.intToString(context.getNumAtomBlocks());
        defines["NUM_ATOMS"] = context.intToString(context.getNumAtoms());
        defines["PADDING"] = context.doubleToString(paddedCutoff-maxCutoff);
        defines["PADDED_CUTOFF"] = context.doubleToString(paddedCutoff);
        defines["PADDED_CUTOFF_SQUARED"] = context.doubleToString(paddedCutoff*paddedCutoff);
        defines["NUM_TILES_WITH_EXCLUSIONS"] = context.intToString(exclusionTiles.getSize());
        if (usePeriodic)
            defines["USE_PERIODIC"] = "1";
        if (context.getBoxIsTriclinic())
            defines["TRICLINIC"] = "1";
        if (useLargeBlocks)
            defines["USE_LARGE_BLOCKS"] = "1";
        if (useDeviceBox)
            defines["USE_DEVICE_BOX"] = "1";
        if (!context.getUseDoublePrecision())
            defines["USE_TOP2_DISP"] = "1";
        if (useMortonTorus)
            defines["USE_MORTON_TORUS"] = "1";
        defines["MAX_EXCLUSIONS"] = context.intToString(maxExclusions);
        defines["WARPS_PER_BLOCK"] = context.intToString(findWarpsPerBlock);
        defines["MAX_BITS_FOR_PAIRS"] = (canUsePairList ? (context.getComputeCapability() < 8.0 ? "2" : "3") : "0");
        int binShift = 1;
        while (1<<binShift <= context.getNumAtomBlocks())
            binShift++;
        defines["BIN_SHIFT"] = context.intToString(binShift);
        defines["BLOCK_INDEX_MASK"] = context.intToString((1<<binShift)-1);
        CUmodule interactingBlocksProgram = context.createModule(CudaKernelSources::vectorOps+CudaKernelSources::findInteractingBlocks, defines);
        kernels.checkDisplacementKernel = context.getKernel(interactingBlocksProgram, "checkDisplacement");
        kernels.findBlockBoundsKernel = context.getKernel(interactingBlocksProgram, "findBlockBounds");
        kernels.computeSortKeysKernel = context.getKernel(interactingBlocksProgram, "sortBlocksBySize");
        kernels.sortBoxDataKernel = context.getKernel(interactingBlocksProgram, "sortBoxData");
        kernels.findInteractingBlocksKernel = context.getKernel(interactingBlocksProgram, "findBlocksWithInteractions");
    }
    groupKernels[groups] = kernels;
}

CUfunction CudaNonbondedUtilities::createInteractionKernel(const string& source, vector<ComputeParameterInfo>& params, vector<ComputeParameterInfo>& arguments, bool useExclusions, bool isSymmetric, int groups, bool includeForces, bool includeEnergy) {
    map<string, string> replacements;
    replacements["COMPUTE_INTERACTION"] = source;
    const string suffixes[] = {"x", "y", "z", "w"};
    stringstream localData;
    int localDataSize = 0;
    for (const ComputeParameterInfo& param : params) {
        if (param.getNumComponents() == 1)
            localData<<param.getType()<<" "<<param.getName()<<";\n";
        else {
            for (int j = 0; j < param.getNumComponents(); ++j)
                localData<<param.getComponentType()<<" "<<param.getName()<<"_"<<suffixes[j]<<";\n";
        }
        localDataSize += param.getSize();
    }
    replacements["ATOM_PARAMETER_DATA"] = localData.str();
    stringstream args;
    for (const ComputeParameterInfo& param : params) {
        args << ", ";
        if (param.isConstant())
            args << "const ";
        args << param.getType();
        args << "* __restrict__ global_";
        args << param.getName();
    }
    for (const ComputeParameterInfo& arg : arguments) {
        args << ", ";
        if (arg.isConstant())
            args << "const ";
        args << arg.getType();
        args << "* __restrict__ ";
        args << arg.getName();
    }
    if (energyParameterDerivatives.size() > 0)
        args << ", mixed* __restrict__ energyParamDerivs";
    replacements["PARAMETER_ARGUMENTS"] = args.str();

    stringstream load1;
    for (const ComputeParameterInfo& param : params) {
        load1 << param.getType();
        load1 << " ";
        load1 << param.getName();
        load1 << "1 = global_";
        load1 << param.getName();
        load1 << "[atom1];\n";
    }
    replacements["LOAD_ATOM1_PARAMETERS"] = load1.str();

    // Part 1. Defines for on diagonal exclusion tiles

    stringstream initDiagShflParams;
    for (const ComputeParameterInfo& param : params) {
        if (param.getNumComponents() == 1) {
            initDiagShflParams << "shfl" << param.getName() << " = real_shfl(" << param.getName() << "1, (tgx+1)&31);\n";
        }
        else {
            for (int j = 0; j < param.getNumComponents(); j++) {
                initDiagShflParams << "shfl" << param.getName() << "." << suffixes[j]
                    << " = real_shfl(" << param.getName() << "1." << suffixes[j] << ", (tgx+1)&31);\n";
            }
        }
    }
    replacements["INIT_DIAG_SHFL_PARAMS"] = initDiagShflParams.str();

    stringstream broadcastWarpData;
    broadcastWarpData << "posq2.x = real_shfl(shflPosq.x, j);\n";
    broadcastWarpData << "posq2.y = real_shfl(shflPosq.y, j);\n";
    broadcastWarpData << "posq2.z = real_shfl(shflPosq.z, j);\n";
    broadcastWarpData << "posq2.w = real_shfl(shflPosq.w, j);\n";
    for (const ComputeParameterInfo& param : params) {
        broadcastWarpData << param.getType() << " shfl" << param.getName() << ";\n";
        for (int j = 0; j < param.getNumComponents(); j++) {
            if (param.getNumComponents() == 1)
                broadcastWarpData << "shfl" << param.getName() << "=real_shfl(" << param.getName() <<"1,j);\n";
            else
                broadcastWarpData << "shfl" << param.getName()+"."+suffixes[j] << "=real_shfl(" << param.getName()+"1."+suffixes[j] <<",j);\n";
        }
    }
    replacements["BROADCAST_WARP_DATA"] = broadcastWarpData.str();
    
    // Part 2. Defines for off-diagonal exclusions, and neighborlist tiles. 
    stringstream declareLocal2;
    for (const ComputeParameterInfo& param : params)
        declareLocal2<<param.getType()<<" shfl"<<param.getName()<<";\n";
    replacements["DECLARE_LOCAL_PARAMETERS"] = declareLocal2.str();

    stringstream loadLocal2;
    for (const ComputeParameterInfo& param : params)
        loadLocal2<<"shfl"<<param.getName()<<" = global_"<<param.getName()<<"[j];\n";
    replacements["LOAD_LOCAL_PARAMETERS_FROM_GLOBAL"] = loadLocal2.str();
   
    stringstream load2j;
    for (const ComputeParameterInfo& param : params)
        load2j<<param.getType()<<" "<<param.getName()<<"2 = shfl"<<param.getName()<<";\n";
    replacements["LOAD_ATOM2_PARAMETERS"] = load2j.str();

    stringstream load2g;
    for (const ComputeParameterInfo& param : params)
        load2g<<param.getType()<<" "<<param.getName()<<"2 = global_"<<param.getName()<<"[atom2];\n";
    replacements["LOAD_ATOM2_PARAMETERS_FROM_GLOBAL"] = load2g.str();
    
    stringstream clearLocal;
    for (const ComputeParameterInfo& param : params) {
        clearLocal<<"shfl"<<param.getName()<<" = ";
        if (param.getNumComponents() == 1)
            clearLocal<<"0;\n";
        else
            clearLocal<<"make_"<<param.getType()<<"(0);\n";
    }
    replacements["CLEAR_LOCAL_PARAMETERS"] = clearLocal.str();

    stringstream initDerivs;
    for (int i = 0; i < energyParameterDerivatives.size(); i++)
        initDerivs<<"mixed energyParamDeriv"<<i<<" = 0;\n";
    replacements["INIT_DERIVATIVES"] = initDerivs.str();
    stringstream saveDerivs;
    const vector<string>& allParamDerivNames = context.getEnergyParamDerivNames();
    int numDerivs = allParamDerivNames.size();
    for (int i = 0; i < energyParameterDerivatives.size(); i++)
        for (int index = 0; index < numDerivs; index++)
            if (allParamDerivNames[index] == energyParameterDerivatives[i])
                saveDerivs<<"energyParamDerivs[GLOBAL_ID*"<<numDerivs<<"+"<<index<<"] += energyParamDeriv"<<i<<";\n";
    replacements["SAVE_DERIVATIVES"] = saveDerivs.str();

    stringstream shuffleWarpData;
    shuffleWarpData << "shflPosq.x = real_shfl(shflPosq.x, tgx+1);\n";
    shuffleWarpData << "shflPosq.y = real_shfl(shflPosq.y, tgx+1);\n";
    shuffleWarpData << "shflPosq.z = real_shfl(shflPosq.z, tgx+1);\n";
    shuffleWarpData << "shflPosq.w = real_shfl(shflPosq.w, tgx+1);\n";
    shuffleWarpData << "shflForce.x = real_shfl(shflForce.x, tgx+1);\n";
    shuffleWarpData << "shflForce.y = real_shfl(shflForce.y, tgx+1);\n";
    shuffleWarpData << "shflForce.z = real_shfl(shflForce.z, tgx+1);\n";
    for (const ComputeParameterInfo& param : params) {
        if (param.getNumComponents() == 1)
            shuffleWarpData<<"shfl"<<param.getName()<<"=real_shfl(shfl"<<param.getName()<<", tgx+1);\n";
        else {
            for (int j = 0; j < param.getNumComponents(); j++) {
                // looks something like shflsigmaEpsilon.x = real_shfl(shflsigmaEpsilon.x,tgx+1);
                shuffleWarpData<<"shfl"<<param.getName()
                    <<"."<<suffixes[j]<<"=real_shfl(shfl"
                    <<param.getName()<<"."<<suffixes[j]
                    <<", tgx+1);\n";
            }
        }
    }
    replacements["SHUFFLE_WARP_DATA"] = shuffleWarpData.str();

    map<string, string> defines;
    if (useCutoff)
        defines["USE_CUTOFF"] = "1";
    if (usePeriodic)
        defines["USE_PERIODIC"] = "1";
    if (useExclusions)
        defines["USE_EXCLUSIONS"] = "1";
    if (isSymmetric)
        defines["USE_SYMMETRIC"] = "1";
    if (useNeighborList)
        defines["USE_NEIGHBOR_LIST"] = "1";
    if (useDeviceBox)
        defines["USE_DEVICE_BOX"] = "1";
    if (useFastForce)
        defines["USE_FAST_FORCE"] = "1";
    if (context.getPlatformData().deterministicForces)
        defines["DETERMINISTIC_FORCES"] = "1";
    defines["ENABLE_SHUFFLE"] = "1";
    if (includeForces)
        defines["INCLUDE_FORCES"] = "1";
    if (includeEnergy)
        defines["INCLUDE_ENERGY"] = "1";
    defines["THREAD_BLOCK_SIZE"] = context.intToString(forceThreadBlockSize);
    double maxCutoff = 0.0;
    for (int i = 0; i < 32; i++) {
        if ((groups&(1<<i)) != 0) {
            double cutoff = groupCutoff[i];
            maxCutoff = max(maxCutoff, cutoff);
            defines["CUTOFF_"+context.intToString(i)+"_SQUARED"] = context.doubleToString(cutoff*cutoff);
            defines["CUTOFF_"+context.intToString(i)] = context.doubleToString(cutoff);
        }
    }
    defines["MAX_CUTOFF"] = context.doubleToString(maxCutoff);
    defines["MAX_CUTOFF_SQUARED"] = context.doubleToString(maxCutoff*maxCutoff);
    defines["PADDING"] = context.doubleToString(padCutoff(maxCutoff)-maxCutoff);
    bool useFastTiled = (useNeighborList && useCutoff && isSymmetric && !context.getUseDoublePrecision() &&
                         source.find("atom2") == string::npos && energyParameterDerivatives.empty() &&
                         params.size() <= 1 && (params.empty() || params[0].getNumComponents() <= 2));
    if (useFastTiled) {
        defines["FAST_REGISTER_TILED_NB"] = "1";
        if (params.empty()) {
            replacements["SMEM_PARAM2_DECL"] = "";
            replacements["SMEM_PARAM2_STORE"] = "";
            replacements["SMEM_PARAM2_LOAD"] = "";
            replacements["DECL_ATOM1_Q_PARAMS"] = "";
            replacements["LOAD_ATOM1_Q_PARAMS"] = "";
            replacements["BIND_ATOM1_0"] = "";
            replacements["BIND_ATOM1_1"] = "";
            replacements["BIND_ATOM1_2"] = "";
            replacements["BIND_ATOM1_3"] = "";
        }
        else {
            const ComputeParameterInfo& p = params[0];
            string t = p.getType();
            string n = p.getName();
            string zeroVal = (p.getNumComponents() == 1 ? "0" : "make_"+t+"(0)");
            replacements["SMEM_PARAM2_DECL"] = "__shared__ "+t+" smemParam2[THREAD_BLOCK_SIZE];\n";
            replacements["SMEM_PARAM2_STORE"] = "smemParam2[threadIdx.x] = (origAtom2 < PADDED_NUM_ATOMS ? global_"+n+"[origAtom2] : "+zeroVal+");\n";
            replacements["SMEM_PARAM2_LOAD"] = t+" "+n+"2 = smemParam2[tbx + jSlot];\n";
            replacements["DECL_ATOM1_Q_PARAMS"] = t+" param1_0, param1_1, param1_2, param1_3;\n";
            replacements["LOAD_ATOM1_Q_PARAMS"] = "param1_0 = global_"+n+"[atom1_0]; param1_1 = global_"+n+"[atom1_1]; param1_2 = global_"+n+"[atom1_2]; param1_3 = global_"+n+"[atom1_3];\n";
            replacements["BIND_ATOM1_0"] = t+" "+n+"1 = param1_0;\n";
            replacements["BIND_ATOM1_1"] = t+" "+n+"1 = param1_1;\n";
            replacements["BIND_ATOM1_2"] = t+" "+n+"1 = param1_2;\n";
            replacements["BIND_ATOM1_3"] = t+" "+n+"1 = param1_3;\n";
        }
    }
    else {
        replacements["SMEM_PARAM2_DECL"] = "";
        replacements["SMEM_PARAM2_STORE"] = "";
        replacements["SMEM_PARAM2_LOAD"] = "";
        replacements["DECL_ATOM1_Q_PARAMS"] = "";
        replacements["LOAD_ATOM1_Q_PARAMS"] = "";
        replacements["BIND_ATOM1_0"] = "";
        replacements["BIND_ATOM1_1"] = "";
        replacements["BIND_ATOM1_2"] = "";
        replacements["BIND_ATOM1_3"] = "";
    }
    bool useEwaldRational = false;
    if (hasEwaldTable && !ewaldTableConflict && !context.getUseDoublePrecision() && useCutoff && useFastTiled && ewaldTableCutoff > 0.0) {
        const double pi = 3.14159265358979323846;
        const double twoOverSqrtPi = 2.0 / sqrt(pi);
        const double rc2 = ewaldTableCutoff * ewaldTableCutoff;
        const double a = ewaldTableAlpha;
        const double a2 = a * a;
        const double a3 = a2 * a;
        const double umax = a2 * rc2;
        if (umax > 0.0 && umax <= 9.0) {
            auto fitRationalP3Q4 = [&](bool isEnergy, double pOut[4], double qOut[5]) -> bool {
                const int npts = 160;
                double xs[160], ys[160];
                for (int k = 0; k < npts; k++) {
                    double u = umax * 0.5 * (1.0 - cos(pi * (k + 0.5) / npts));
                    xs[k] = u;
                    if (u < 1e-8) {
                        if (!isEnergy)
                            ys[k] = (2.0 / 3.0) * twoOverSqrtPi * (1.0 - 0.6 * u + (3.0 / 14.0) * u * u - (1.0 / 18.0) * u * u * u);
                        else
                            ys[k] = twoOverSqrtPi * (1.0 - u / 3.0 + 0.1 * u * u - u * u * u / 42.0);
                    }
                    else {
                        double s = sqrt(u);
                        if (!isEnergy)
                            ys[k] = (erf(s) - twoOverSqrtPi * s * exp(-u)) / (u * s);
                        else
                            ys[k] = erf(s) / s;
                    }
                }
                double p[4] = {};
                double q[5] = {1.0, 0.0, 0.0, 0.0, 0.0};
                for (int iter = 0; iter < 12; iter++) {
                    double M[8][9] = {};
                    for (int k = 0; k < npts; k++) {
                        double u = xs[k], y = ys[k];
                        double up[5] = {1.0, u, u*u, u*u*u, u*u*u*u};
                        double qv = q[0] + q[1]*up[1] + q[2]*up[2] + q[3]*up[3] + q[4]*up[4];
                        double w = 1.0 / max(fabs(qv), 1e-6);
                        double row[8];
                        for (int j = 0; j < 4; j++) row[j] = up[j] * w;
                        for (int j = 0; j < 4; j++) row[4 + j] = -y * up[j + 1] * w;
                        double rhs = y * w;
                        for (int i = 0; i < 8; i++) {
                            M[i][8] += row[i] * rhs;
                            for (int j = i; j < 8; j++) M[i][j] += row[i] * row[j];
                        }
                    }
                    for (int i = 0; i < 8; i++)
                        for (int j = 0; j < i; j++) M[i][j] = M[j][i];
                    for (int col = 0; col < 8; col++) {
                        int piv = col;
                        double maxV = fabs(M[col][col]);
                        for (int r = col + 1; r < 8; r++) {
                            double v = fabs(M[r][col]);
                            if (v > maxV) { maxV = v; piv = r; }
                        }
                        if (maxV < 1e-18)
                            return false;
                        if (piv != col) {
                            for (int j = col; j <= 8; j++) std::swap(M[col][j], M[piv][j]);
                        }
                        double d = M[col][col];
                        for (int j = col; j <= 8; j++) M[col][j] /= d;
                        for (int r = 0; r < 8; r++) {
                            if (r != col) {
                                double f = M[r][col];
                                for (int j = col; j <= 8; j++) M[r][j] -= f * M[col][j];
                            }
                        }
                    }
                    for (int j = 0; j < 4; j++) p[j] = M[j][8];
                    q[0] = 1.0;
                    for (int j = 0; j < 4; j++) q[j + 1] = M[4 + j][8];
                }
                for (int j = 0; j < 4; j++) pOut[j] = p[j];
                for (int j = 0; j < 5; j++) qOut[j] = q[j];
                double scale = isEnergy ? (ewaldTableOne4piEps0 * a) : (ewaldTableOne4piEps0 * a3);
                float pr[4], qr[5];
                double a2pow = 1.0;
                for (int j = 0; j < 4; j++) { pr[j] = (float)(scale * p[j] * a2pow); a2pow *= a2; }
                a2pow = 1.0;
                for (int j = 0; j < 5; j++) { qr[j] = (float)(q[j] * a2pow); a2pow *= a2; }
                double maxErr = 0.0;
                float minQ = 1e30f;
                for (int k = 0; k <= 500; k++) {
                    double r2d = rc2 * k / 500.0;
                    float r2f = (float)r2d;
                    float r4f = r2f * r2f;
                    float pv = fmaf(r4f, fmaf(r2f, pr[3], pr[2]), fmaf(r2f, pr[1], pr[0]));
                    float qv = fmaf(r4f, fmaf(r4f, qr[4], fmaf(r2f, qr[3], qr[2])), fmaf(r2f, qr[1], 1.0f));
                    if (qv < minQ) minQ = qv;
                    double u = a2 * r2d;
                    double exact;
                    if (u < 1e-8) {
                        if (!isEnergy)
                            exact = scale * (2.0 / 3.0) * twoOverSqrtPi * (1.0 - 0.6 * u + (3.0 / 14.0) * u * u);
                        else
                            exact = scale * twoOverSqrtPi * (1.0 - u / 3.0 + 0.1 * u * u);
                    }
                    else {
                        double s = sqrt(u);
                        if (!isEnergy)
                            exact = scale * (erf(s) - twoOverSqrtPi * s * exp(-u)) / (u * s);
                        else
                            exact = scale * erf(s) / s;
                    }
                    double err = fabs((double)(pv / qv) - exact);
                    if (err > maxErr) maxErr = err;
                }
                return (minQ >= 0.5f && maxErr < 5.0e-7 * scale);
            };
            double pg3[4], qg4[5], ph3[4], qh4[5];
            bool okG = fitRationalP3Q4(false, pg3, qg4);
            bool okH = (!includeEnergy) || fitRationalP3Q4(true, ph3, qh4);
            if (okG && okH) {
                useEwaldRational = true;
                defines["USE_EWALD_RATIONAL"] = "1";
                defines["USE_EWALD_RATIONAL_P3Q4"] = "1";
                auto fmtF = [](double v) -> string {
                    stringstream ss;
                    ss << setprecision(9) << scientific << (float)v << "f";
                    return ss.str();
                };
                double a2pow = 1.0;
                for (int j = 0; j < 4; j++) {
                    defines["EWALD_GP" + context.intToString(j)] = fmtF(ewaldTableOne4piEps0 * a3 * pg3[j] * a2pow);
                    a2pow *= a2;
                }
                a2pow = a2;
                for (int j = 1; j < 5; j++) {
                    defines["EWALD_GQ" + context.intToString(j)] = fmtF(qg4[j] * a2pow);
                    a2pow *= a2;
                }
                if (includeEnergy) {
                    a2pow = 1.0;
                    for (int j = 0; j < 4; j++) {
                        defines["EWALD_HP" + context.intToString(j)] = fmtF(ewaldTableOne4piEps0 * a * ph3[j] * a2pow);
                        a2pow *= a2;
                    }
                    a2pow = a2;
                    for (int j = 1; j < 5; j++) {
                        defines["EWALD_HQ" + context.intToString(j)] = fmtF(qh4[j] * a2pow);
                        a2pow *= a2;
                    }
                }
                replacements["EWALD_LUT_DECL"] = "";
                int activeInteractionCount = 0;
                for (int i = 0; i < 32; i++)
                    if ((groups&(1<<i)) != 0 && groupInteractionCount.find(i) != groupInteractionCount.end())
                        activeInteractionCount += groupInteractionCount[i];
                if (activeInteractionCount == 1 && source.find("SKIP_LJ_INTERACTION") != string::npos &&
                        params.size() == 1 && params[0].getName() == "sigmaEpsilon" && params[0].getType() == "float2")
                    defines["USE_LJ_SKIP_COMPACT"] = "1";
            }
        }
        if (!useEwaldRational && umax > 0.0 && umax <= 16.5) {
            auto solveLinear10 = [](double A[10][10], double b[10], double sol[10]) -> bool {
                double M[10][11];
                for (int i = 0; i < 10; i++) {
                    for (int j = 0; j < 10; j++) M[i][j] = A[i][j];
                    M[i][10] = b[i];
                }
                for (int col = 0; col < 10; col++) {
                    int piv = col;
                    double maxV = fabs(M[col][col]);
                    for (int r = col + 1; r < 10; r++) {
                        double v = fabs(M[r][col]);
                        if (v > maxV) { maxV = v; piv = r; }
                    }
                    if (maxV < 1e-18)
                        return false;
                    if (piv != col) {
                        for (int j = col; j <= 10; j++) std::swap(M[col][j], M[piv][j]);
                    }
                    double d = M[col][col];
                    for (int j = col; j <= 10; j++) M[col][j] /= d;
                    for (int r = 0; r < 10; r++) {
                        if (r != col) {
                            double f = M[r][col];
                            for (int j = col; j <= 10; j++) M[r][j] -= f * M[col][j];
                        }
                    }
                }
                for (int i = 0; i < 10; i++) sol[i] = M[i][10];
                return true;
            };
            auto fitRationalP4Q5 = [&](bool isEnergy, double pOut[5], double qOut[6]) -> bool {
                const int npts = 160;
                double xs[160], ys[160];
                for (int k = 0; k < npts; k++) {
                    double u = umax * 0.5 * (1.0 - cos(pi * (k + 0.5) / npts));
                    xs[k] = u;
                    if (u < 1e-8) {
                        if (!isEnergy)
                            ys[k] = (2.0 / 3.0) * twoOverSqrtPi * (1.0 - 0.6 * u + (3.0 / 14.0) * u * u - (1.0 / 18.0) * u * u * u);
                        else
                            ys[k] = twoOverSqrtPi * (1.0 - u / 3.0 + 0.1 * u * u - u * u * u / 42.0);
                    }
                    else {
                        double s = sqrt(u);
                        if (!isEnergy)
                            ys[k] = (erf(s) - twoOverSqrtPi * s * exp(-u)) / (u * s);
                        else
                            ys[k] = erf(s) / s;
                    }
                }
                double q[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                double p[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                for (int iter = 0; iter < 12; iter++) {
                    double ATA[10][10] = {};
                    double ATb[10] = {};
                    for (int k = 0; k < npts; k++) {
                        double u = xs[k], y = ys[k];
                        double upow[6];
                        upow[0] = 1.0;
                        for (int j = 1; j <= 5; j++) upow[j] = upow[j-1] * u;
                        double qv = q[0] + q[1]*upow[1] + q[2]*upow[2] + q[3]*upow[3] + q[4]*upow[4] + q[5]*upow[5];
                        double w = 1.0 / max(fabs(qv), 1e-6);
                        double row[10];
                        for (int j = 0; j < 5; j++) row[j] = upow[j] * w;
                        for (int j = 0; j < 5; j++) row[5 + j] = -y * upow[j + 1] * w;
                        double rhs = y * w;
                        for (int i = 0; i < 10; i++) {
                            ATb[i] += row[i] * rhs;
                            for (int j = i; j < 10; j++) ATA[i][j] += row[i] * row[j];
                        }
                    }
                    for (int i = 0; i < 10; i++)
                        for (int j = 0; j < i; j++) ATA[i][j] = ATA[j][i];
                    double sol[10];
                    if (!solveLinear10(ATA, ATb, sol))
                        return false;
                    for (int j = 0; j < 5; j++) p[j] = sol[j];
                    q[0] = 1.0;
                    for (int j = 0; j < 5; j++) q[j + 1] = sol[5 + j];
                }
                for (int j = 0; j < 5; j++) pOut[j] = p[j];
                for (int j = 0; j < 6; j++) qOut[j] = q[j];
                // Verify accuracy and denominator safety in FP32 on [0, rc2].
                double scale = isEnergy ? (ewaldTableOne4piEps0 * a) : (ewaldTableOne4piEps0 * a3);
                float pr[5], qr[6];
                double a2pow = 1.0;
                for (int j = 0; j < 5; j++) { pr[j] = (float)(scale * p[j] * a2pow); a2pow *= a2; }
                a2pow = 1.0;
                for (int j = 0; j < 6; j++) { qr[j] = (float)(q[j] * a2pow); a2pow *= a2; }
                double maxErr = 0.0;
                float minQ = 1e30f;
                for (int k = 0; k <= 500; k++) {
                    double r2d = rc2 * k / 500.0;
                    float r2f = (float)r2d;
                    float r4f = r2f * r2f;
                    float pv = (pr[0] + r2f*pr[1]) + r4f*((pr[2] + r2f*pr[3]) + r4f*pr[4]);
                    float qv = (1.0f + r2f*qr[1]) + r4f*((qr[2] + r2f*qr[3]) + r4f*(qr[4] + r2f*qr[5]));
                    if (qv < minQ) minQ = qv;
                    double u = a2 * r2d;
                    double exact;
                    if (u < 1e-8) {
                        if (!isEnergy)
                            exact = scale * (2.0 / 3.0) * twoOverSqrtPi * (1.0 - 0.6 * u + (3.0 / 14.0) * u * u);
                        else
                            exact = scale * twoOverSqrtPi * (1.0 - u / 3.0 + 0.1 * u * u);
                    }
                    else {
                        double s = sqrt(u);
                        if (!isEnergy)
                            exact = scale * (erf(s) - twoOverSqrtPi * s * exp(-u)) / (u * s);
                        else
                            exact = scale * erf(s) / s;
                    }
                    double err = fabs((double)(pv / qv) - exact);
                    if (err > maxErr) maxErr = err;
                }
                return (minQ >= 0.5f && maxErr < 5e-6 * scale);
            };
            double pg[5], qg[6], ph[5], qh[6];
            bool okG = fitRationalP4Q5(false, pg, qg);
            bool okH = (!includeEnergy) || fitRationalP4Q5(true, ph, qh);
            if (okG && okH) {
                useEwaldRational = true;
                defines["USE_EWALD_RATIONAL"] = "1";
                auto fmtF = [](double v) -> string {
                    stringstream ss;
                    ss << setprecision(9) << scientific << (float)v << "f";
                    return ss.str();
                };
                double a2pow = 1.0;
                for (int j = 0; j < 5; j++) {
                    defines["EWALD_GP" + context.intToString(j)] = fmtF(ewaldTableOne4piEps0 * a3 * pg[j] * a2pow);
                    a2pow *= a2;
                }
                a2pow = a2;
                for (int j = 1; j < 6; j++) {
                    defines["EWALD_GQ" + context.intToString(j)] = fmtF(qg[j] * a2pow);
                    a2pow *= a2;
                }
                if (includeEnergy) {
                    a2pow = 1.0;
                    for (int j = 0; j < 5; j++) {
                        defines["EWALD_HP" + context.intToString(j)] = fmtF(ewaldTableOne4piEps0 * a * ph[j] * a2pow);
                        a2pow *= a2;
                    }
                    a2pow = a2;
                    for (int j = 1; j < 6; j++) {
                        defines["EWALD_HQ" + context.intToString(j)] = fmtF(qh[j] * a2pow);
                        a2pow *= a2;
                    }
                }
                replacements["EWALD_LUT_DECL"] = "";
                int activeInteractionCount = 0;
                for (int i = 0; i < 32; i++)
                    if ((groups&(1<<i)) != 0 && groupInteractionCount.find(i) != groupInteractionCount.end())
                        activeInteractionCount += groupInteractionCount[i];
                if (activeInteractionCount == 1 && source.find("SKIP_LJ_INTERACTION") != string::npos &&
                        params.size() == 1 && params[0].getName() == "sigmaEpsilon" && params[0].getType() == "float2")
                    defines["USE_LJ_SKIP_COMPACT"] = "1";
            }
        }
        if (!useEwaldRational) {
            defines["USE_EWALD_FORCE_LUT"] = "1";
            defines["EWALD_LUT_SCALE"] = context.doubleToString(64.0 / rc2);
            const double h = rc2 / 64.0;
            double t[4];
            for (int k = 0; k < 4; k++)
                t[k] = 0.5 * (1.0 + cos((2*k + 1) * pi / 8.0));
            float g0[64], g1[64], g2[64], g3[64];
            float h0[64], h1[64], h2[64], h3[64];
            for (int s = 0; s < 64; s++) {
                double yg[4], yh[4];
                for (int k = 0; k < 4; k++) {
                    double r2v = (s + t[k]) * h;
                    if (r2v < 1e-10) {
                        double a2r2 = a2 * r2v;
                        yg[k] = ewaldTableOne4piEps0 * (2.0 / 3.0) * twoOverSqrtPi * a3 * (1.0 - 0.6 * a2r2 + (3.0 / 14.0) * a2r2 * a2r2);
                        yh[k] = ewaldTableOne4piEps0 * twoOverSqrtPi * a * (1.0 - (1.0 / 3.0) * a2r2 + 0.1 * a2r2 * a2r2);
                    }
                    else {
                        double rv = sqrt(r2v);
                        double u = a * rv;
                        double erfu = erf(u);
                        yg[k] = ewaldTableOne4piEps0 * (erfu - twoOverSqrtPi * u * exp(-u * u)) / (r2v * rv);
                        yh[k] = ewaldTableOne4piEps0 * erfu / rv;
                    }
                }
                for (int which = 0; which < 2; which++) {
                    double* y = (which == 0 ? yg : yh);
                    double d01 = (y[1]-y[0])/(t[1]-t[0]);
                    double d12 = (y[2]-y[1])/(t[2]-t[1]);
                    double d23 = (y[3]-y[2])/(t[3]-t[2]);
                    double d012 = (d12-d01)/(t[2]-t[0]);
                    double d123 = (d23-d12)/(t[3]-t[1]);
                    double d0123 = (d123-d012)/(t[3]-t[0]);
                    double c3 = d0123;
                    double c2 = d012 - d0123*(t[0]+t[1]+t[2]);
                    double c1 = d01 - d012*(t[0]+t[1]) + d0123*(t[0]*t[1]+t[0]*t[2]+t[1]*t[2]);
                    double c0 = y[0] - d01*t[0] + d012*t[0]*t[1] - d0123*t[0]*t[1]*t[2];
                    if (which == 0) {
                        g0[s] = (float)c0; g1[s] = (float)c1; g2[s] = (float)c2; g3[s] = (float)c3;
                    }
                    else {
                        h0[s] = (float)c0; h1[s] = (float)c1; h2[s] = (float)c2; h3[s] = (float)c3;
                    }
                }
            }
            stringstream lut;
            lut << setprecision(9) << scientific;
            lut << "static __constant__ float4 cEwaldG[64] = {\n";
            for (int s = 0; s < 64; s++)
                lut << "    {" << g0[s] << "f, " << g1[s] << "f, " << g2[s] << "f, " << g3[s] << "f}" << (s < 63 ? ",\n" : "\n");
            lut << "};\n";
            if (includeEnergy) {
                lut << "static __constant__ float4 cEwaldH[64] = {\n";
                for (int s = 0; s < 64; s++)
                    lut << "    {" << h0[s] << "f, " << h1[s] << "f, " << h2[s] << "f, " << h3[s] << "f}" << (s < 63 ? ",\n" : "\n");
                lut << "};\n";
            }
            replacements["EWALD_LUT_DECL"] = lut.str();
        }
    }
    else {
        replacements["EWALD_LUT_DECL"] = "";
    }
    defines["NUM_ATOMS"] = context.intToString(context.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = context.intToString(context.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = context.intToString(context.getNumAtomBlocks());
    defines["TILE_SIZE"] = context.intToString(CudaContext::TileSize);
    int numExclusionTiles = exclusionTiles.getSize();
    defines["NUM_TILES_WITH_EXCLUSIONS"] = context.intToString(numExclusionTiles);
    int numContexts = context.getPlatformData().contexts.size();
    int startExclusionIndex = context.getContextIndex()*numExclusionTiles/numContexts;
    int endExclusionIndex = (context.getContextIndex()+1)*numExclusionTiles/numContexts;
    defines["FIRST_EXCLUSION_TILE"] = context.intToString(startExclusionIndex);
    defines["LAST_EXCLUSION_TILE"] = context.intToString(endExclusionIndex);
    if ((localDataSize/4)%2 == 0 && !context.getUseDoublePrecision())
        defines["PARAMETER_SIZE_IS_EVEN"] = "1";
    CUmodule program = context.createModule(CudaKernelSources::vectorOps+context.replaceStrings(kernelSource, replacements), defines);
    CUfunction kernel = context.getKernel(program, "computeNonbonded");
    return kernel;
}

void CudaNonbondedUtilities::setKernelSource(const string& source) {
    kernelSource = source;
}
