#define WARPS_PER_GROUP (THREAD_BLOCK_SIZE/TILE_SIZE)

EWALD_LUT_DECL

//support for 64 bit shuffles
static __inline__ __device__ float real_shfl(float var, int srcLane) {
    return SHFL(var, srcLane);
}

static __inline__ __device__ float real_shfl(int var, int srcLane) {
    return SHFL(var, srcLane);
}

static __inline__ __device__ double real_shfl(double var, int srcLane) {
    int hi, lo;
    asm volatile("mov.b64 { %0, %1 }, %2;" : "=r"(lo), "=r"(hi) : "d"(var));
    hi = SHFL(hi, srcLane);
    lo = SHFL(lo, srcLane);
    return __hiloint2double( hi, lo );
}

static __inline__ __device__ long long real_shfl(long long var, int srcLane) {
    int hi, lo;
    asm volatile("mov.b64 { %0, %1 }, %2;" : "=r"(lo), "=r"(hi) : "l"(var));
    hi = SHFL(hi, srcLane);
    lo = SHFL(lo, srcLane);
    // unforunately there isn't an __nv_hiloint2long(hi,lo) intrinsic cast
    int2 fuse; fuse.x = lo; fuse.y = hi;
    return *reinterpret_cast<long long*>(&fuse);
}

/**
 * Save one force axis using 32-bit fastForce (scale 2^14) when safe, else 64-bit forceBuffers.
 */
static __inline__ __device__ void addFastForceAxis(int idx, real f,
#ifdef USE_FAST_FORCE
        int* __restrict__ fastForce, int* __restrict__ longForceDirty,
#endif
        unsigned long long* __restrict__ forceBuffers) {
    if (f != 0) {
#ifdef USE_FAST_FORCE
        if (fabsf((float)f) < 4096.0f)
            atomicAdd(&fastForce[idx], __float2int_rn((float)f * 16384.0f));
        else {
            atomicAdd(&forceBuffers[idx], static_cast<unsigned long long>(realToFixedPoint(f)));
            if (longForceDirty[0] == 0) longForceDirty[0] = 1;
        }
#else
        atomicAdd(&forceBuffers[idx], static_cast<unsigned long long>(realToFixedPoint(f)));
#endif
    }
}

/**
 * Save the force on a single atom.
 */
__device__ void saveSingleForce(int atom, real3 force,
#ifdef USE_FAST_FORCE
        int* __restrict__ fastForce, int* __restrict__ longForceDirty,
#endif
        unsigned long long* __restrict__ forceBuffers) {
#ifdef USE_FAST_FORCE
    addFastForceAxis(atom, force.x, fastForce, longForceDirty, forceBuffers);
    addFastForceAxis(atom+PADDED_NUM_ATOMS, force.y, fastForce, longForceDirty, forceBuffers);
    addFastForceAxis(atom+2*PADDED_NUM_ATOMS, force.z, fastForce, longForceDirty, forceBuffers);
#else
    if (force.x != 0)
        atomicAdd(&forceBuffers[atom], static_cast<unsigned long long>(realToFixedPoint(force.x)));
    if (force.y != 0)
        atomicAdd(&forceBuffers[atom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.y)));
    if (force.z != 0)
        atomicAdd(&forceBuffers[atom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.z)));
#endif
}

/**
 * Compute nonbonded interactions. The kernel is separated into two parts,
 * tiles with exclusions and tiles without exclusions. It relies heavily on 
 * implicit warp-level synchronization. A tile is defined by two atom blocks 
 * each of warpsize. Each warp computes a range of tiles.
 * 
 * Tiles with exclusions compute the entire set of interactions across
 * atom blocks, equal to warpsize*warpsize. In order to avoid access conflicts 
 * the forces are computed and accumulated diagonally in the manner shown below
 * where, suppose
 *
 * [a-h] comprise atom block 1, [i-p] comprise atom block 2
 *
 * 1 denotes the first set of calculations within the warp
 * 2 denotes the second set of calculations within the warp
 * ... etc.
 * 
 *        threads
 *     0 1 2 3 4 5 6 7
 *         atom1 
 * L    a b c d e f g h 
 * o  i 1 2 3 4 5 6 7 8
 * c  j 8 1 2 3 4 5 6 7
 * a  k 7 8 1 2 3 4 5 6
 * l  l 6 7 8 1 2 3 4 5
 * D  m 5 6 7 8 1 2 3 4 
 * a  n 4 5 6 7 8 1 2 3
 * t  o 3 4 5 6 7 8 1 2
 * a  p 2 3 4 5 6 7 8 1
 *
 * Tiles without exclusions read off directly from the neighbourlist interactingAtoms
 * and follows the same force accumulation method. If more there are more interactingTiles
 * than the size of the neighbourlist initially allocated, the neighbourlist is rebuilt
 * and the full tileset is computed. This should happen on the first step, and very rarely 
 * afterwards.
 *
 * On CUDA devices that support the shuffle intrinsic, on diagonal exclusion tiles use
 * __shfl to broadcast. For all other types of tiles __shfl is used to pass around the 
 * forces, positions, and parameters when computing the forces. 
 *
 * [out]forceBuffers    - forces on each atom to eventually be accumulated
 * [out]energyBuffer    - energyBuffer to eventually be accumulated
 * [in]posq             - x,y,z,charge 
 * [in]exclusions       - 1024-bit flags denoting atom-atom exclusions for each tile
 * [in]exclusionTiles   - x,y denotes the indices of tiles that have an exclusion
 * [in]startTileIndex   - index into first tile to be processed
 * [in]numTileIndices   - number of tiles this context is responsible for processing
 * [in]int tiles        - the atom block for each tile
 * [in]interactionCount - total number of tiles that have an interaction
 * [in]maxTiles         - stores the size of the neighbourlist in case it needs 
 *                      - to be expanded
 * [in]periodicBoxSize  - size of the Periodic Box, last dimension (w) not used
 * [in]invPeriodicBox   - inverse of the periodicBoxSize, pre-computed for speed
 * [in]blockCenter      - the center of each block in euclidean coordinates
 * [in]blockSize        - size of the each block, radiating from the center
 *                      - x is half the distance of total length
 *                      - y is half the distance of total width
 *                      - z is half the distance of total height
 *                      - w is not used
 * [in]interactingAtoms - a list of interactions within a given tile     
 *
 */
extern "C" __global__ void computeNonbonded(
        unsigned long long* __restrict__ forceBuffers,
#ifdef USE_FAST_FORCE
        int* __restrict__ fastForce, int* __restrict__ longForceDirty,
#endif
        mixed* __restrict__ energyBuffer, const real4* __restrict__ posq, const tileflags* __restrict__ exclusions,
        const int2* __restrict__ exclusionTiles, unsigned int startTileIndex, unsigned long long numTileIndices
#ifdef USE_CUTOFF
        , const int* __restrict__ tiles, const unsigned int* __restrict__ interactionCount,
#ifdef USE_DEVICE_BOX
        const real4* __restrict__ deviceBox, const real4* __restrict__ lastNLBox,
#else
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
#endif
        unsigned int maxTiles, const real4* __restrict__ blockCenter,
        const real4* __restrict__ blockSize, const unsigned int* __restrict__ interactingAtoms, unsigned int maxSinglePairs,
        const int2* __restrict__ singlePairs
#endif
        PARAMETER_ARGUMENTS) {
#if defined(USE_CUTOFF) && defined(USE_DEVICE_BOX)
    real4 periodicBoxSize = deviceBox[0];
    real4 invPeriodicBoxSize = deviceBox[1];
    real4 periodicBoxVecX = deviceBox[2];
    real4 periodicBoxVecY = deviceBox[3];
    real4 periodicBoxVecZ = deviceBox[4];
    real4 nlPrevBox = lastNLBox[0];
    real boxScaleX = (nlPrevBox.x > (real)0 ? periodicBoxSize.x / nlPrevBox.x : (real)1);
    real boxScaleY = (nlPrevBox.y > (real)0 ? periodicBoxSize.y / nlPrevBox.y : (real)1);
    real boxScaleZ = (nlPrevBox.z > (real)0 ? periodicBoxSize.z / nlPrevBox.z : (real)1);
#elif defined(USE_CUTOFF)
    const real boxScaleX = (real)1, boxScaleY = (real)1, boxScaleZ = (real)1;
#endif
    const unsigned int totalWarps = (blockDim.x*gridDim.x)/TILE_SIZE;
    const unsigned int warp = (blockIdx.x*blockDim.x+threadIdx.x)/TILE_SIZE; // global warpIndex
    const unsigned int tgx = threadIdx.x & (TILE_SIZE-1); // index within the warp
    const unsigned int tbx = threadIdx.x - tgx;           // block warpIndex
#ifdef USE_EWALD_FORCE_LUT
    __shared__ float4 sEwaldG[64];
#ifdef INCLUDE_ENERGY
    __shared__ float4 sEwaldH[64];
#endif
    if (threadIdx.x < 64) {
        sEwaldG[threadIdx.x] = cEwaldG[threadIdx.x];
#ifdef INCLUDE_ENERGY
        sEwaldH[threadIdx.x] = cEwaldH[threadIdx.x];
#endif
    }
    __syncthreads();
#endif
    mixed energy = 0;
    INIT_DERIVATIVES

    // First loop: process tiles that contain exclusions.

    const unsigned int firstExclusionTile = FIRST_EXCLUSION_TILE+warp*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    const unsigned int lastExclusionTile = FIRST_EXCLUSION_TILE+(warp+1)*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    for (int pos = firstExclusionTile; pos < lastExclusionTile; pos++) {
        const int2 tileIndices = exclusionTiles[pos];
        const unsigned int x = tileIndices.x;
        const unsigned int y = tileIndices.y;
        real3 force = make_real3(0);
        unsigned int atom1 = x*TILE_SIZE + tgx;
        real4 posq1 = posq[atom1];
        LOAD_ATOM1_PARAMETERS
#ifdef USE_EXCLUSIONS
        tileflags excl = exclusions[pos*TILE_SIZE+tgx];
#endif
        const bool hasExclusions = true;
        if (x == y) {
            // This tile is on the diagonal.
#if defined(USE_SYMMETRIC) && defined(USE_CUTOFF) && defined(USE_EXCLUSIONS) && !defined(USE_DOUBLE_PRECISION) && defined(FAST_REGISTER_TILED_NB)
#ifdef USE_PERIODIC
            bool diagSinglePbc = false;
            if (numTileIndices > 0) {
                real4 blockSizeX = blockSize[x];
                diagSinglePbc = (0.5f*periodicBoxSize.x - (boxScaleX*blockSizeX.x + PADDING) >= MAX_CUTOFF &&
                                 0.5f*periodicBoxSize.y - (boxScaleY*blockSizeX.y + PADDING) >= MAX_CUTOFF &&
                                 0.5f*periodicBoxSize.z - (boxScaleZ*blockSizeX.z + PADDING) >= MAX_CUTOFF);
                if (diagSinglePbc) {
                    real4 blockCenterX = blockCenter[x];
                    blockCenterX.x *= boxScaleX; blockCenterX.y *= boxScaleY; blockCenterX.z *= boxScaleZ;
                    APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1, blockCenterX)
                }
            }
#endif
            tileflags rotExcl = (excl >> tgx) | (excl << (TILE_SIZE - tgx));
            rotExcl >>= 1;
            real4 shflPosq;
            shflPosq.x = real_shfl(posq1.x, (tgx + 1) & 31);
            shflPosq.y = real_shfl(posq1.y, (tgx + 1) & 31);
            shflPosq.z = real_shfl(posq1.z, (tgx + 1) & 31);
            shflPosq.w = real_shfl(posq1.w, (tgx + 1) & 31);
            real3 shflForce = make_real3(0);
            DECLARE_LOCAL_PARAMETERS
            INIT_DIAG_SHFL_PARAMS
            for (unsigned int step = 1; step <= 15; step++) {
                int atom2 = x*TILE_SIZE + ((tgx + step) & 31);
                real4 posq2 = shflPosq;
                real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                if (!diagSinglePbc) {
                    APPLY_PERIODIC_TO_DELTA(delta)
                }
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                bool active = (atom1 < NUM_ATOMS && atom2 < NUM_ATOMS && (rotExcl & 0x1) && r2 < MAX_CUTOFF_SQUARED);
                if (__any_sync(0xffffffff, active)) {
                    real safeR2 = active ? r2 : (real)1.0f;
                    real invR = RSQRT(safeR2);
                    real r = safeR2 * invR;
                    LOAD_ATOM2_PARAMETERS
                    real dEdR = 0.0f;
                    bool isExcluded = !active;
                    real tempEnergy = 0.0f;
                    const real interactionScale = 1.0f;
                    COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                    energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                    delta *= dEdR;
                    force.x -= delta.x; force.y -= delta.y; force.z -= delta.z;
                    shflForce.x += delta.x; shflForce.y += delta.y; shflForce.z += delta.z;
#endif
                }
                SHUFFLE_WARP_DATA
                rotExcl >>= 1;
            }
            {
                int atom2 = x*TILE_SIZE + (tgx ^ 16);
                real4 posq2 = shflPosq;
                real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                if (!diagSinglePbc) {
                    APPLY_PERIODIC_TO_DELTA(delta)
                }
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                bool active = (atom1 < NUM_ATOMS && atom2 < NUM_ATOMS && (rotExcl & 0x1) && r2 < MAX_CUTOFF_SQUARED);
                if (__any_sync(0xffffffff, active)) {
                    real safeR2 = active ? r2 : (real)1.0f;
                    real invR = RSQRT(safeR2);
                    real r = safeR2 * invR;
                    LOAD_ATOM2_PARAMETERS
                    real dEdR = 0.0f;
                    bool isExcluded = !active;
                    real tempEnergy = 0.0f;
                    const real interactionScale = 0.5f;
                    COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                    energy += 0.5f * tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                    force.x -= delta.x * dEdR; force.y -= delta.y * dEdR; force.z -= delta.z * dEdR;
#endif
                }
#ifdef INCLUDE_FORCES
                force.x += __shfl_xor_sync(0xffffffff, shflForce.x, 16);
                force.y += __shfl_xor_sync(0xffffffff, shflForce.y, 16);
                force.z += __shfl_xor_sync(0xffffffff, shflForce.z, 16);
#endif
            }
#else
            real4 shflPosq = posq1;

            // we do not need to fetch parameters from global since this is a symmetric tile
            // instead we can broadcast the values using shuffle
            for (unsigned int j = 0; j < TILE_SIZE; j++) {
                int atom2 = tbx+j;
                real4 posq2;
                BROADCAST_WARP_DATA
                real3 delta = make_real3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
#ifdef USE_PERIODIC
                APPLY_PERIODIC_TO_DELTA(delta)
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                real invR = RSQRT(r2);
                real r = r2*invR;
                LOAD_ATOM2_PARAMETERS
                atom2 = y*TILE_SIZE+j;
#ifdef USE_SYMMETRIC
                real dEdR = 0.0f;
#else
                real3 dEdR1 = make_real3(0);
                real3 dEdR2 = make_real3(0);
#endif
#ifdef USE_EXCLUSIONS
                bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS || !(excl & 0x1));
#endif
                real tempEnergy = 0.0f;
                const real interactionScale = 0.5f;
                COMPUTE_INTERACTION
                energy += 0.5f*tempEnergy;
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
                force.x -= delta.x*dEdR;
                force.y -= delta.y*dEdR;
                force.z -= delta.z*dEdR;
#else
                force.x -= dEdR1.x;
                force.y -= dEdR1.y;
                force.z -= dEdR1.z;
#endif
#endif
#ifdef USE_EXCLUSIONS
                excl >>= 1;
#endif
            }
#endif
        }
        else {
            // This is an off-diagonal tile.
            unsigned int j = y*TILE_SIZE + tgx;
            real4 shflPosq = posq[j];
            real3 shflForce;
            shflForce.x = 0.0f;
            shflForce.y = 0.0f;
            shflForce.z = 0.0f;
            DECLARE_LOCAL_PARAMETERS
            LOAD_LOCAL_PARAMETERS_FROM_GLOBAL
#ifdef USE_EXCLUSIONS
            excl = (excl >> tgx) | (excl << (TILE_SIZE - tgx));
#endif
#if defined(USE_SYMMETRIC) && defined(USE_CUTOFF) && defined(USE_EXCLUSIONS) && !defined(USE_DOUBLE_PRECISION) && defined(FAST_REGISTER_TILED_NB)
#ifdef USE_PERIODIC
            bool offSinglePbc = false;
            if (numTileIndices > 0) {
                real4 blockSizeX = blockSize[x];
                offSinglePbc = (0.5f*periodicBoxSize.x - (boxScaleX*blockSizeX.x + PADDING) >= MAX_CUTOFF &&
                                0.5f*periodicBoxSize.y - (boxScaleY*blockSizeX.y + PADDING) >= MAX_CUTOFF &&
                                0.5f*periodicBoxSize.z - (boxScaleZ*blockSizeX.z + PADDING) >= MAX_CUTOFF);
                if (offSinglePbc) {
                    real4 blockCenterX = blockCenter[x];
                    blockCenterX.x *= boxScaleX; blockCenterX.y *= boxScaleY; blockCenterX.z *= boxScaleZ;
                    APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1, blockCenterX)
                    APPLY_PERIODIC_TO_POS_WITH_CENTER(shflPosq, blockCenterX)
                }
            }
#endif
            unsigned int tj = tgx;
            for (j = 0; j < TILE_SIZE; j++) {
                int atom2 = y*TILE_SIZE + tj;
                real4 posq2 = shflPosq;
                real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                if (!offSinglePbc) {
                    APPLY_PERIODIC_TO_DELTA(delta)
                }
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                bool active = (atom1 < NUM_ATOMS && atom2 < NUM_ATOMS && (excl & 0x1) && r2 < MAX_CUTOFF_SQUARED);
                if (__any_sync(0xffffffff, active)) {
                    real safeR2 = active ? r2 : (real)1.0f;
                    real invR = RSQRT(safeR2);
                    real r = safeR2 * invR;
                    LOAD_ATOM2_PARAMETERS
                    real dEdR = 0.0f;
                    bool isExcluded = !active;
                    real tempEnergy = 0.0f;
                    const real interactionScale = 1.0f;
                    COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                    energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                    delta *= dEdR;
                    force.x -= delta.x; force.y -= delta.y; force.z -= delta.z;
                    shflForce.x += delta.x; shflForce.y += delta.y; shflForce.z += delta.z;
#endif
                }
                SHUFFLE_WARP_DATA
                excl >>= 1;
                tj = (tj + 1) & (TILE_SIZE - 1);
            }
#else
            unsigned int tj = tgx;
            for (j = 0; j < TILE_SIZE; j++) {
                int atom2 = tbx+tj;
                real4 posq2 = shflPosq;
                real3 delta = make_real3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
#ifdef USE_PERIODIC
                APPLY_PERIODIC_TO_DELTA(delta)
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                real invR = RSQRT(r2);
                real r = r2*invR;
                LOAD_ATOM2_PARAMETERS
                atom2 = y*TILE_SIZE+tj;
#ifdef USE_SYMMETRIC
                real dEdR = 0.0f;
#else
                real3 dEdR1 = make_real3(0);
                real3 dEdR2 = make_real3(0);
#endif
#ifdef USE_EXCLUSIONS
                bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS || !(excl & 0x1));
#endif
                real tempEnergy = 0.0f;
                const real interactionScale = 1.0f;
                COMPUTE_INTERACTION
                energy += tempEnergy;
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
                delta *= dEdR;
                force.x -= delta.x;
                force.y -= delta.y;
                force.z -= delta.z;
                shflForce.x += delta.x;
                shflForce.y += delta.y;
                shflForce.z += delta.z;
#else // !USE_SYMMETRIC
                force.x -= dEdR1.x;
                force.y -= dEdR1.y;
                force.z -= dEdR1.z;
                shflForce.x += dEdR2.x;
                shflForce.y += dEdR2.y;
                shflForce.z += dEdR2.z;
#endif // end USE_SYMMETRIC
#endif
                SHUFFLE_WARP_DATA
#ifdef USE_EXCLUSIONS
                excl >>= 1;
#endif
                // cycles the indices
                // 0 1 2 3 4 5 6 7 -> 1 2 3 4 5 6 7 0
                tj = (tj + 1) & (TILE_SIZE - 1);
            }
#endif
            const unsigned int offset = y*TILE_SIZE + tgx;
            // write results for off diagonal tiles
#ifdef INCLUDE_FORCES
#ifdef USE_FAST_FORCE
            addFastForceAxis(offset, shflForce.x, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(offset+PADDED_NUM_ATOMS, shflForce.y, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(offset+2*PADDED_NUM_ATOMS, shflForce.z, fastForce, longForceDirty, forceBuffers);
#else
            if (shflForce.x != 0)
                atomicAdd(&forceBuffers[offset], static_cast<unsigned long long>(realToFixedPoint(shflForce.x)));
            if (shflForce.y != 0)
                atomicAdd(&forceBuffers[offset+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.y)));
            if (shflForce.z != 0)
                atomicAdd(&forceBuffers[offset+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.z)));
#endif
#endif
        }
        // Write results for on and off diagonal tiles
#ifdef INCLUDE_FORCES
        const unsigned int offset = x*TILE_SIZE + tgx;
#ifdef USE_FAST_FORCE
        addFastForceAxis(offset, force.x, fastForce, longForceDirty, forceBuffers);
        addFastForceAxis(offset+PADDED_NUM_ATOMS, force.y, fastForce, longForceDirty, forceBuffers);
        addFastForceAxis(offset+2*PADDED_NUM_ATOMS, force.z, fastForce, longForceDirty, forceBuffers);
#else
        atomicAdd(&forceBuffers[offset], static_cast<unsigned long long>(realToFixedPoint(force.x)));
        atomicAdd(&forceBuffers[offset+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.y)));
        atomicAdd(&forceBuffers[offset+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.z)));
#endif
#endif
    }

    // Second loop: tiles without exclusions, either from the neighbor list (with cutoff) or just enumerating all
    // of them (no cutoff).

#ifdef FAST_REGISTER_TILED_NB
    const unsigned int numTiles = interactionCount[0];
    if (numTiles > maxTiles)
        return; // There wasn't enough memory for the neighbor list.
    int pos = (int) (warp*(long long)numTiles/totalWarps);
    int end = (int) ((warp+1)*(long long)numTiles/totalWarps);
    const unsigned int rLane = tgx & 7;
    const unsigned int cLane = tgx >> 3;
    __shared__ real4 smemPosq2[THREAD_BLOCK_SIZE];
    SMEM_PARAM2_DECL
#ifdef INCLUDE_FORCES
    __shared__ real smemF2x[THREAD_BLOCK_SIZE];
    __shared__ real smemF2y[THREAD_BLOCK_SIZE];
    __shared__ real smemF2z[THREAD_BLOCK_SIZE];
#endif
#ifdef USE_LJ_SKIP_COMPACT
    __shared__ unsigned char smemValidX[THREAD_BLOCK_SIZE];
    const unsigned int laneMask = (1u << tgx) - 1u;
    unsigned int prevXDst = 0u;
    unsigned int xNumLJ = 0u;
#endif
    int prevX = -1;
    real4 posq1_0 = make_real4(0, 0, 0, 0), posq1_1 = make_real4(0, 0, 0, 0);
    real4 posq1_2 = make_real4(0, 0, 0, 0), posq1_3 = make_real4(0, 0, 0, 0);
    DECL_ATOM1_Q_PARAMS
    real3 f1_0 = make_real3(0), f1_1 = make_real3(0), f1_2 = make_real3(0), f1_3 = make_real3(0);
    real4 blockCenterX = make_real4(0, 0, 0, 0);
    bool singlePeriodicCopy = false;
    bool iValid0 = false, iValid1 = false, iValid2 = false, iValid3 = false;

    while (pos < end) {
        const bool hasExclusions = false;
        int x = tiles[pos];
        if (x != prevX) {
#ifndef DETERMINISTIC_FORCES
            if (prevX != -1) {
#ifdef INCLUDE_FORCES
                f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 8); f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 16);
                f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 8); f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 16);
                f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 8); f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 16);
                f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 8); f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 16);
                f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 8); f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 16);
                f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 8); f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 16);
                f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 8); f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 16);
                f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 8); f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 16);
                f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 8); f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 16);
                f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 8); f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 16);
                f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 8); f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 16);
                f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 8); f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 16);
                real3 outF = (cLane == 0 ? f1_0 : (cLane == 1 ? f1_1 : (cLane == 2 ? f1_2 : f1_3)));
                unsigned int outAtom = prevX*TILE_SIZE + tgx;
#ifdef USE_LJ_SKIP_COMPACT
                smemF2x[tbx + tgx] = outF.x;
                smemF2y[tbx + tgx] = outF.y;
                smemF2z[tbx + tgx] = outF.z;
                __syncwarp();
                if (outAtom < NUM_ATOMS) {
                    real ox = smemF2x[tbx + prevXDst];
                    real oy = smemF2y[tbx + prevXDst];
                    real oz = smemF2z[tbx + prevXDst];
#ifdef USE_FAST_FORCE
                    addFastForceAxis(outAtom, ox, fastForce, longForceDirty, forceBuffers);
                    addFastForceAxis(outAtom+PADDED_NUM_ATOMS, oy, fastForce, longForceDirty, forceBuffers);
                    addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, oz, fastForce, longForceDirty, forceBuffers);
#else
                    atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(ox)));
                    atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oy)));
                    atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oz)));
#endif
                }
                __syncwarp();
#else
                if (outAtom < NUM_ATOMS) {
#ifdef USE_FAST_FORCE
                    addFastForceAxis(outAtom, outF.x, fastForce, longForceDirty, forceBuffers);
                    addFastForceAxis(outAtom+PADDED_NUM_ATOMS, outF.y, fastForce, longForceDirty, forceBuffers);
                    addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, outF.z, fastForce, longForceDirty, forceBuffers);
#else
                    atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(outF.x)));
                    atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.y)));
                    atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.z)));
#endif
                }
#endif
#endif
            }
#endif
            prevX = x;
            f1_0 = make_real3(0); f1_1 = make_real3(0); f1_2 = make_real3(0); f1_3 = make_real3(0);
#ifdef USE_LJ_SKIP_COMPACT
            unsigned int atomX = x*TILE_SIZE + tgx;
            bool validX = (atomX < NUM_ATOMS);
            real4 xPos = (validX ? posq[atomX] : make_real4(0, 0, 0, 0));
            float2 xParam = (validX ? global_sigmaEpsilon[atomX] : make_float2(0.0f, 0.0f));
#ifdef USE_PERIODIC
            real4 blockSizeX = blockSize[x];
            singlePeriodicCopy = (0.5f*periodicBoxSize.x - (boxScaleX*blockSizeX.x + PADDING) >= MAX_CUTOFF &&
                                  0.5f*periodicBoxSize.y - (boxScaleY*blockSizeX.y + PADDING) >= MAX_CUTOFF &&
                                  0.5f*periodicBoxSize.z - (boxScaleZ*blockSizeX.z + PADDING) >= MAX_CUTOFF);
            if (singlePeriodicCopy) {
                blockCenterX = blockCenter[x];
                blockCenterX.x *= boxScaleX; blockCenterX.y *= boxScaleY; blockCenterX.z *= boxScaleZ;
                APPLY_PERIODIC_TO_POS_WITH_CENTER(xPos, blockCenterX)
            }
#endif
            bool xHasLJ = validX && (xParam.y != 0.0f);
            unsigned int xLjMask = __ballot_sync(0xffffffff, xHasLJ);
            xNumLJ = __popc(xLjMask);
            prevXDst = xHasLJ ? __popc(xLjMask & laneMask) : (xNumLJ + __popc((~xLjMask) & laneMask));
            smemPosq2[tbx + prevXDst] = xPos;
            smemParam2[tbx + prevXDst] = xParam;
            smemValidX[tbx + prevXDst] = validX ? 1 : 0;
            __syncwarp();
            posq1_0 = smemPosq2[tbx + rLane];      param1_0 = smemParam2[tbx + rLane];      iValid0 = (smemValidX[tbx + rLane] != 0);
            posq1_1 = smemPosq2[tbx + rLane + 8];  param1_1 = smemParam2[tbx + rLane + 8];  iValid1 = (smemValidX[tbx + rLane + 8] != 0);
            posq1_2 = smemPosq2[tbx + rLane + 16]; param1_2 = smemParam2[tbx + rLane + 16]; iValid2 = (smemValidX[tbx + rLane + 16] != 0);
            posq1_3 = smemPosq2[tbx + rLane + 24]; param1_3 = smemParam2[tbx + rLane + 24]; iValid3 = (smemValidX[tbx + rLane + 24] != 0);
            __syncwarp();
#else
            unsigned int atom1_0 = x*TILE_SIZE + rLane;
            unsigned int atom1_1 = atom1_0 + 8;
            unsigned int atom1_2 = atom1_0 + 16;
            unsigned int atom1_3 = atom1_0 + 24;
            iValid0 = (atom1_0 < NUM_ATOMS);
            iValid1 = (atom1_1 < NUM_ATOMS);
            iValid2 = (atom1_2 < NUM_ATOMS);
            iValid3 = (atom1_3 < NUM_ATOMS);
            posq1_0 = posq[atom1_0];
            posq1_1 = posq[atom1_1];
            posq1_2 = posq[atom1_2];
            posq1_3 = posq[atom1_3];
            LOAD_ATOM1_Q_PARAMS
#ifdef USE_PERIODIC
            real4 blockSizeX = blockSize[x];
            singlePeriodicCopy = (0.5f*periodicBoxSize.x - (boxScaleX*blockSizeX.x + PADDING) >= MAX_CUTOFF &&
                                  0.5f*periodicBoxSize.y - (boxScaleY*blockSizeX.y + PADDING) >= MAX_CUTOFF &&
                                  0.5f*periodicBoxSize.z - (boxScaleZ*blockSizeX.z + PADDING) >= MAX_CUTOFF);
            if (singlePeriodicCopy) {
                blockCenterX = blockCenter[x];
                blockCenterX.x *= boxScaleX; blockCenterX.y *= boxScaleY; blockCenterX.z *= boxScaleZ;
                APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1_0, blockCenterX)
                APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1_1, blockCenterX)
                APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1_2, blockCenterX)
                APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1_3, blockCenterX)
            }
#endif
#endif
        }
        unsigned int origAtom2 = interactingAtoms[pos*TILE_SIZE + tgx];
#ifdef USE_LJ_SKIP_COMPACT
        bool jValidLane = (origAtom2 < NUM_ATOMS);
        real4 jPos = (origAtom2 < PADDED_NUM_ATOMS ? posq[origAtom2] : make_real4(0, 0, 0, 0));
        float2 jParam = (origAtom2 < PADDED_NUM_ATOMS ? global_sigmaEpsilon[origAtom2] : make_float2(0.0f, 0.0f));
#ifdef USE_PERIODIC
        if (singlePeriodicCopy) {
            APPLY_PERIODIC_TO_POS_WITH_CENTER(jPos, blockCenterX)
        }
#endif
        bool jHasLJ = jValidLane && (jParam.y != 0.0f);
        bool jNoLJ  = jValidLane && (jParam.y == 0.0f);
        unsigned int jLjMask   = __ballot_sync(0xffffffff, jHasLJ);
        unsigned int jNoLjMask = __ballot_sync(0xffffffff, jNoLJ);
        unsigned int jNumLJ    = __popc(jLjMask);
        unsigned int jNumValid = jNumLJ + __popc(jNoLjMask);
        unsigned int jDst = jHasLJ ? __popc(jLjMask & laneMask)
                          : (jNoLJ ? (jNumLJ + __popc(jNoLjMask & laneMask))
                                   : (jNumValid + __popc((~(jLjMask | jNoLjMask)) & laneMask)));
        smemPosq2[tbx + jDst] = jPos;
        smemParam2[tbx + jDst] = jParam;
        __syncwarp();
        unsigned int kEndValid = (jNumValid + 3u) >> 2;
        unsigned int kEndLJ = (xNumLJ > 0u) ? ((jNumLJ + 3u) >> 2) : 0u;

#ifdef USE_PERIODIC
        if (singlePeriodicCopy) {
            // Loop 1: j-groups containing LJ-active atoms (only when xNumLJ > 0).
            for (unsigned int k = 0; k < kEndLJ; k++) {
                unsigned int jSlot = (k << 2) | cLane;
                real4 posq2 = smemPosq2[tbx + jSlot];
                float2 sigmaEpsilon2 = smemParam2[tbx + jSlot];
                bool jValid = (jSlot < jNumValid);
                real3 f2 = make_real3(0);
                bool f2NonZero = false;
                // Quarter 0 (xNumLJ > 0 guaranteed here)
                {
                    real4 posq1 = posq1_0;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid0 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_0
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_0.x -= delta.x; f1_0.y -= delta.y; f1_0.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 1
                {
                    real4 posq1 = posq1_1;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid1 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        if (xNumLJ > 8u) {
                            BIND_ATOM1_1
                            COMPUTE_INTERACTION
                        }
                        else {
#define SKIP_LJ_INTERACTION
                            COMPUTE_INTERACTION
#undef SKIP_LJ_INTERACTION
                        }
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_1.x -= delta.x; f1_1.y -= delta.y; f1_1.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 2
                {
                    real4 posq1 = posq1_2;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid2 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        if (xNumLJ > 16u) {
                            BIND_ATOM1_2
                            COMPUTE_INTERACTION
                        }
                        else {
#define SKIP_LJ_INTERACTION
                            COMPUTE_INTERACTION
#undef SKIP_LJ_INTERACTION
                        }
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_2.x -= delta.x; f1_2.y -= delta.y; f1_2.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 3
                {
                    real4 posq1 = posq1_3;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid3 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        if (xNumLJ > 24u) {
                            BIND_ATOM1_3
                            COMPUTE_INTERACTION
                        }
                        else {
#define SKIP_LJ_INTERACTION
                            COMPUTE_INTERACTION
#undef SKIP_LJ_INTERACTION
                        }
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_3.x -= delta.x; f1_3.y -= delta.y; f1_3.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
#ifdef INCLUDE_FORCES
                if (f2NonZero) {
                    f2.x += __shfl_xor_sync(0xffffffff, f2.x, 1); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 2); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 4);
                    f2.y += __shfl_xor_sync(0xffffffff, f2.y, 1); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 2); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 4);
                    f2.z += __shfl_xor_sync(0xffffffff, f2.z, 1); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 2); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 4);
                }
                if (rLane == 0) {
                    smemF2x[tbx + jSlot] = f2.x;
                    smemF2y[tbx + jSlot] = f2.y;
                    smemF2z[tbx + jSlot] = f2.z;
                }
#endif
            }
            // Loop 2: 100% Coulomb-only j-groups (zero LJ ops, zero smemParam2 loads).
            for (unsigned int k = kEndLJ; k < kEndValid; k++) {
                unsigned int jSlot = (k << 2) | cLane;
                real4 posq2 = smemPosq2[tbx + jSlot];
                bool jValid = (jSlot < jNumValid);
                real3 f2 = make_real3(0);
                bool f2NonZero = false;
#define SKIP_LJ_INTERACTION
                // Quarter 0
                {
                    real4 posq1 = posq1_0;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid0 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_0.x -= delta.x; f1_0.y -= delta.y; f1_0.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 1
                {
                    real4 posq1 = posq1_1;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid1 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_1.x -= delta.x; f1_1.y -= delta.y; f1_1.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 2
                {
                    real4 posq1 = posq1_2;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid2 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_2.x -= delta.x; f1_2.y -= delta.y; f1_2.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 3
                {
                    real4 posq1 = posq1_3;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid3 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_3.x -= delta.x; f1_3.y -= delta.y; f1_3.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
#undef SKIP_LJ_INTERACTION
#ifdef INCLUDE_FORCES
                if (f2NonZero) {
                    f2.x += __shfl_xor_sync(0xffffffff, f2.x, 1); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 2); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 4);
                    f2.y += __shfl_xor_sync(0xffffffff, f2.y, 1); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 2); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 4);
                    f2.z += __shfl_xor_sync(0xffffffff, f2.z, 1); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 2); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 4);
                }
                if (rLane == 0) {
                    smemF2x[tbx + jSlot] = f2.x;
                    smemF2y[tbx + jSlot] = f2.y;
                    smemF2z[tbx + jSlot] = f2.z;
                }
#endif
            }
        }
        else
#endif
        {
            for (unsigned int k = 0; k < kEndValid; k++) {
                unsigned int jSlot = (k << 2) | cLane;
                real4 posq2 = smemPosq2[tbx + jSlot];
                float2 sigmaEpsilon2 = smemParam2[tbx + jSlot];
                bool jValid = (jSlot < jNumValid);
                real3 f2 = make_real3(0);
                // Quarter 0
                {
                    real4 posq1 = posq1_0;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid0 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_0
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_0.x -= delta.x; f1_0.y -= delta.y; f1_0.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 1
                {
                    real4 posq1 = posq1_1;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid1 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_1
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_1.x -= delta.x; f1_1.y -= delta.y; f1_1.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 2
                {
                    real4 posq1 = posq1_2;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid2 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_2
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_2.x -= delta.x; f1_2.y -= delta.y; f1_2.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 3
                {
                    real4 posq1 = posq1_3;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid3 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_3
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_3.x -= delta.x; f1_3.y -= delta.y; f1_3.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
#ifdef INCLUDE_FORCES
                f2.x += __shfl_xor_sync(0xffffffff, f2.x, 1); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 2); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 4);
                f2.y += __shfl_xor_sync(0xffffffff, f2.y, 1); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 2); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 4);
                f2.z += __shfl_xor_sync(0xffffffff, f2.z, 1); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 2); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 4);
                if (rLane == 0) {
                    smemF2x[tbx + jSlot] = f2.x;
                    smemF2y[tbx + jSlot] = f2.y;
                    smemF2z[tbx + jSlot] = f2.z;
                }
#endif
            }
        }
        __syncwarp();
#ifdef INCLUDE_FORCES
        if (jValidLane) {
            real fx = smemF2x[tbx + jDst];
            real fy = smemF2y[tbx + jDst];
            real fz = smemF2z[tbx + jDst];
#ifdef USE_FAST_FORCE
            addFastForceAxis(origAtom2, fx, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(origAtom2+PADDED_NUM_ATOMS, fy, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(origAtom2+2*PADDED_NUM_ATOMS, fz, fastForce, longForceDirty, forceBuffers);
#else
            if (fx != 0)
                atomicAdd(&forceBuffers[origAtom2], static_cast<unsigned long long>(realToFixedPoint(fx)));
            if (fy != 0)
                atomicAdd(&forceBuffers[origAtom2+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(fy)));
            if (fz != 0)
                atomicAdd(&forceBuffers[origAtom2+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(fz)));
#endif
        }
#endif
#else
        unsigned int validJMask = __ballot_sync(0xffffffff, origAtom2 < NUM_ATOMS);
        real4 jPos = (origAtom2 < PADDED_NUM_ATOMS ? posq[origAtom2] : make_real4(0, 0, 0, 0));
#ifdef USE_PERIODIC
        if (singlePeriodicCopy) {
            APPLY_PERIODIC_TO_POS_WITH_CENTER(jPos, blockCenterX)
        }
#endif
        smemPosq2[threadIdx.x] = jPos;
        SMEM_PARAM2_STORE
        __syncwarp();

#ifdef USE_PERIODIC
        if (singlePeriodicCopy) {
            for (unsigned int k = 0; k < 8; k++) {
                if (((validJMask >> (k << 2)) & 0xfu) == 0u)
                    break;
                unsigned int jSlot = (k << 2) | cLane;
                real4 posq2 = smemPosq2[tbx + jSlot];
                SMEM_PARAM2_LOAD
                bool jValid = ((validJMask >> jSlot) & 1u) != 0;
                real3 f2 = make_real3(0);
                bool f2NonZero = false;
                // Quarter 0
                {
                    real4 posq1 = posq1_0;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid0 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_0
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_0.x -= delta.x; f1_0.y -= delta.y; f1_0.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 1
                {
                    real4 posq1 = posq1_1;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid1 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_1
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_1.x -= delta.x; f1_1.y -= delta.y; f1_1.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 2
                {
                    real4 posq1 = posq1_2;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid2 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_2
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_2.x -= delta.x; f1_2.y -= delta.y; f1_2.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 3
                {
                    real4 posq1 = posq1_3;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid3 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        f2NonZero = true;
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_3
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_3.x -= delta.x; f1_3.y -= delta.y; f1_3.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
#ifdef INCLUDE_FORCES
                if (f2NonZero) {
                    f2.x += __shfl_xor_sync(0xffffffff, f2.x, 1); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 2); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 4);
                    f2.y += __shfl_xor_sync(0xffffffff, f2.y, 1); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 2); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 4);
                    f2.z += __shfl_xor_sync(0xffffffff, f2.z, 1); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 2); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 4);
                }
                if (rLane == 0) {
                    smemF2x[tbx + jSlot] = f2.x;
                    smemF2y[tbx + jSlot] = f2.y;
                    smemF2z[tbx + jSlot] = f2.z;
                }
#endif
            }
        }
        else
#endif
        {
            for (unsigned int k = 0; k < 8; k++) {
                if (((validJMask >> (k << 2)) & 0xfu) == 0u)
                    break;
                unsigned int jSlot = (k << 2) | cLane;
                real4 posq2 = smemPosq2[tbx + jSlot];
                SMEM_PARAM2_LOAD
                bool jValid = ((validJMask >> jSlot) & 1u) != 0;
                real3 f2 = make_real3(0);
                // Quarter 0
                {
                    real4 posq1 = posq1_0;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid0 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_0
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_0.x -= delta.x; f1_0.y -= delta.y; f1_0.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 1
                {
                    real4 posq1 = posq1_1;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid1 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_1
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_1.x -= delta.x; f1_1.y -= delta.y; f1_1.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 2
                {
                    real4 posq1 = posq1_2;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid2 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_2
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_2.x -= delta.x; f1_2.y -= delta.y; f1_2.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
                // Quarter 3
                {
                    real4 posq1 = posq1_3;
                    real3 delta = make_real3(posq2.x - posq1.x, posq2.y - posq1.y, posq2.z - posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    bool active = jValid && iValid3 && (r2 < MAX_CUTOFF_SQUARED);
                    if (__any_sync(0xffffffff, active)) {
                        real safeR2 = active ? r2 : (real)1.0f;
                        real invR = RSQRT(safeR2);
                        real r = safeR2 * invR;
                        BIND_ATOM1_3
                        real dEdR = 0.0f;
                        bool isExcluded = !active;
                        real tempEnergy = 0.0f;
                        const real interactionScale = 1.0f;
                        COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
                        energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
                        delta *= dEdR;
                        f1_3.x -= delta.x; f1_3.y -= delta.y; f1_3.z -= delta.z;
                        f2.x += delta.x; f2.y += delta.y; f2.z += delta.z;
#endif
                    }
                }
#ifdef INCLUDE_FORCES
                f2.x += __shfl_xor_sync(0xffffffff, f2.x, 1); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 2); f2.x += __shfl_xor_sync(0xffffffff, f2.x, 4);
                f2.y += __shfl_xor_sync(0xffffffff, f2.y, 1); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 2); f2.y += __shfl_xor_sync(0xffffffff, f2.y, 4);
                f2.z += __shfl_xor_sync(0xffffffff, f2.z, 1); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 2); f2.z += __shfl_xor_sync(0xffffffff, f2.z, 4);
                if (rLane == 0) {
                    smemF2x[tbx + jSlot] = f2.x;
                    smemF2y[tbx + jSlot] = f2.y;
                    smemF2z[tbx + jSlot] = f2.z;
                }
#endif
            }
        }
        __syncwarp();
#ifdef INCLUDE_FORCES
        if (origAtom2 < NUM_ATOMS) {
            real fx = smemF2x[threadIdx.x];
            real fy = smemF2y[threadIdx.x];
            real fz = smemF2z[threadIdx.x];
#ifdef USE_FAST_FORCE
            addFastForceAxis(origAtom2, fx, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(origAtom2+PADDED_NUM_ATOMS, fy, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(origAtom2+2*PADDED_NUM_ATOMS, fz, fastForce, longForceDirty, forceBuffers);
#else
            if (fx != 0)
                atomicAdd(&forceBuffers[origAtom2], static_cast<unsigned long long>(realToFixedPoint(fx)));
            if (fy != 0)
                atomicAdd(&forceBuffers[origAtom2+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(fy)));
            if (fz != 0)
                atomicAdd(&forceBuffers[origAtom2+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(fz)));
#endif
        }
#endif
#endif
#ifdef DETERMINISTIC_FORCES
#ifdef INCLUDE_FORCES
        f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 8); f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 16);
        f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 8); f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 16);
        f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 8); f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 16);
        f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 8); f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 16);
        f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 8); f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 16);
        f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 8); f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 16);
        f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 8); f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 16);
        f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 8); f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 16);
        f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 8); f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 16);
        f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 8); f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 16);
        f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 8); f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 16);
        f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 8); f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 16);
        {
            real3 outF = (cLane == 0 ? f1_0 : (cLane == 1 ? f1_1 : (cLane == 2 ? f1_2 : f1_3)));
            unsigned int outAtom = x*TILE_SIZE + tgx;
#ifdef USE_LJ_SKIP_COMPACT
            __syncwarp();
            smemF2x[tbx + tgx] = outF.x;
            smemF2y[tbx + tgx] = outF.y;
            smemF2z[tbx + tgx] = outF.z;
            __syncwarp();
            if (outAtom < NUM_ATOMS) {
                real ox = smemF2x[tbx + prevXDst];
                real oy = smemF2y[tbx + prevXDst];
                real oz = smemF2z[tbx + prevXDst];
#ifdef USE_FAST_FORCE
                addFastForceAxis(outAtom, ox, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(outAtom+PADDED_NUM_ATOMS, oy, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, oz, fastForce, longForceDirty, forceBuffers);
#else
                atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(ox)));
                atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oy)));
                atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oz)));
#endif
            }
            __syncwarp();
#else
            if (outAtom < NUM_ATOMS) {
#ifdef USE_FAST_FORCE
                addFastForceAxis(outAtom, outF.x, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(outAtom+PADDED_NUM_ATOMS, outF.y, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, outF.z, fastForce, longForceDirty, forceBuffers);
#else
                atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(outF.x)));
                atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.y)));
                atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.z)));
#endif
            }
#endif
        }
        f1_0 = make_real3(0); f1_1 = make_real3(0); f1_2 = make_real3(0); f1_3 = make_real3(0);
#endif
#endif
        pos++;
    }
#ifndef DETERMINISTIC_FORCES
    if (prevX != -1) {
#ifdef INCLUDE_FORCES
        f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 8); f1_0.x += __shfl_xor_sync(0xffffffff, f1_0.x, 16);
        f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 8); f1_0.y += __shfl_xor_sync(0xffffffff, f1_0.y, 16);
        f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 8); f1_0.z += __shfl_xor_sync(0xffffffff, f1_0.z, 16);
        f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 8); f1_1.x += __shfl_xor_sync(0xffffffff, f1_1.x, 16);
        f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 8); f1_1.y += __shfl_xor_sync(0xffffffff, f1_1.y, 16);
        f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 8); f1_1.z += __shfl_xor_sync(0xffffffff, f1_1.z, 16);
        f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 8); f1_2.x += __shfl_xor_sync(0xffffffff, f1_2.x, 16);
        f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 8); f1_2.y += __shfl_xor_sync(0xffffffff, f1_2.y, 16);
        f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 8); f1_2.z += __shfl_xor_sync(0xffffffff, f1_2.z, 16);
        f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 8); f1_3.x += __shfl_xor_sync(0xffffffff, f1_3.x, 16);
        f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 8); f1_3.y += __shfl_xor_sync(0xffffffff, f1_3.y, 16);
        f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 8); f1_3.z += __shfl_xor_sync(0xffffffff, f1_3.z, 16);
        real3 outF = (cLane == 0 ? f1_0 : (cLane == 1 ? f1_1 : (cLane == 2 ? f1_2 : f1_3)));
        unsigned int outAtom = prevX*TILE_SIZE + tgx;
#ifdef USE_LJ_SKIP_COMPACT
        smemF2x[tbx + tgx] = outF.x;
        smemF2y[tbx + tgx] = outF.y;
        smemF2z[tbx + tgx] = outF.z;
        __syncwarp();
        if (outAtom < NUM_ATOMS) {
            real ox = smemF2x[tbx + prevXDst];
            real oy = smemF2y[tbx + prevXDst];
            real oz = smemF2z[tbx + prevXDst];
#ifdef USE_FAST_FORCE
            addFastForceAxis(outAtom, ox, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(outAtom+PADDED_NUM_ATOMS, oy, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, oz, fastForce, longForceDirty, forceBuffers);
#else
            atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(ox)));
            atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oy)));
            atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(oz)));
#endif
        }
#else
        if (outAtom < NUM_ATOMS) {
#ifdef USE_FAST_FORCE
            addFastForceAxis(outAtom, outF.x, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(outAtom+PADDED_NUM_ATOMS, outF.y, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(outAtom+2*PADDED_NUM_ATOMS, outF.z, fastForce, longForceDirty, forceBuffers);
#else
            atomicAdd(&forceBuffers[outAtom], static_cast<unsigned long long>(realToFixedPoint(outF.x)));
            atomicAdd(&forceBuffers[outAtom+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.y)));
            atomicAdd(&forceBuffers[outAtom+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(outF.z)));
#endif
        }
#endif
#endif
    }
#endif
#else
#ifdef USE_NEIGHBOR_LIST
    const unsigned int numTiles = interactionCount[0];
    if (numTiles > maxTiles)
        return; // There wasn't enough memory for the neighbor list.
    int pos = (int) (warp*(long long)numTiles/totalWarps);
    int end = (int) ((warp+1)*(long long)numTiles/totalWarps);
#else
    int pos = (int) (startTileIndex+warp*numTileIndices/totalWarps);
    int end = (int) (startTileIndex+(warp+1)*numTileIndices/totalWarps);
    int skipBase = 0;
    int currentSkipIndex = tbx;
    __shared__ volatile int skipTiles[THREAD_BLOCK_SIZE];
    skipTiles[threadIdx.x] = -1;
#endif
    // atomIndices can probably be shuffled as well
    // but it probably wouldn't make things any faster
    __shared__ int atomIndices[THREAD_BLOCK_SIZE];
    
    while (pos < end) {
        const bool hasExclusions = false;
        real3 force = make_real3(0);
        bool includeTile = true;

        // Extract the coordinates of this tile.
        int x, y;
        bool singlePeriodicCopy = false;
#ifdef USE_NEIGHBOR_LIST
        x = tiles[pos];
        real4 blockSizeX = blockSize[x];
        singlePeriodicCopy = (0.5f*periodicBoxSize.x - (boxScaleX*blockSizeX.x + PADDING) >= MAX_CUTOFF &&
                              0.5f*periodicBoxSize.y - (boxScaleY*blockSizeX.y + PADDING) >= MAX_CUTOFF &&
                              0.5f*periodicBoxSize.z - (boxScaleZ*blockSizeX.z + PADDING) >= MAX_CUTOFF);
#else
        y = (int) floor(NUM_BLOCKS+0.5f-SQRT((NUM_BLOCKS+0.5f)*(NUM_BLOCKS+0.5f)-2*pos));
        x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        if (x < y || x >= NUM_BLOCKS) { // Occasionally happens due to roundoff error.
            y += (x < y ? -1 : 1);
            x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        }

        // Skip over tiles that have exclusions, since they were already processed.

        while (skipTiles[tbx+TILE_SIZE-1] < pos) {
            if (skipBase+tgx < NUM_TILES_WITH_EXCLUSIONS) {
                int2 tile = exclusionTiles[skipBase+tgx];
                skipTiles[threadIdx.x] = tile.x + tile.y*NUM_BLOCKS - tile.y*(tile.y+1)/2;
            }
            else
                skipTiles[threadIdx.x] = end;
            skipBase += TILE_SIZE;            
            currentSkipIndex = tbx;
        }
        while (skipTiles[currentSkipIndex] < pos)
            currentSkipIndex++;
        includeTile = (skipTiles[currentSkipIndex] != pos);
#endif
        if (includeTile) {
            unsigned int atom1 = x*TILE_SIZE + tgx;
            // Load atom data for this tile.
            real4 posq1 = posq[atom1];
            LOAD_ATOM1_PARAMETERS
#ifdef USE_NEIGHBOR_LIST
            unsigned int j = interactingAtoms[pos*TILE_SIZE+tgx];
#else
            unsigned int j = y*TILE_SIZE + tgx;
#endif
            atomIndices[threadIdx.x] = j;
            DECLARE_LOCAL_PARAMETERS
            real4 shflPosq;
            real3 shflForce;
            shflForce.x = 0.0f;
            shflForce.y = 0.0f;
            shflForce.z = 0.0f;
            if (j < PADDED_NUM_ATOMS) {
                // Load position of atom j from from global memory
                shflPosq = posq[j];
                LOAD_LOCAL_PARAMETERS_FROM_GLOBAL
            }
            else {
                shflPosq = make_real4(0, 0, 0, 0);
                CLEAR_LOCAL_PARAMETERS
            }
#ifdef USE_PERIODIC
            if (singlePeriodicCopy) {
                // The box is small enough that we can just translate all the atoms into a single periodic
                // box, then skip having to apply periodic boundary conditions later.
                real4 blockCenterX = blockCenter[x];
                blockCenterX.x *= boxScaleX; blockCenterX.y *= boxScaleY; blockCenterX.z *= boxScaleZ;
                APPLY_PERIODIC_TO_POS_WITH_CENTER(posq1, blockCenterX)
                APPLY_PERIODIC_TO_POS_WITH_CENTER(shflPosq, blockCenterX)
                unsigned int tj = tgx;
                for (j = 0; j < TILE_SIZE; j++) {
                    int atom2 = tbx+tj;
                    real4 posq2 = shflPosq; 
                    real3 delta = make_real3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    real invR = RSQRT(r2);
                    real r = r2*invR;
                    LOAD_ATOM2_PARAMETERS
                    atom2 = atomIndices[tbx+tj];
#ifdef USE_SYMMETRIC
                    real dEdR = 0.0f;
#else
                    real3 dEdR1 = make_real3(0);
                    real3 dEdR2 = make_real3(0);
#endif
#ifdef USE_EXCLUSIONS
                    bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS);
#endif
                    real tempEnergy = 0.0f;
                    const real interactionScale = 1.0f;
                    COMPUTE_INTERACTION
                    energy += tempEnergy;
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
                    delta *= dEdR;
                    force.x -= delta.x;
                    force.y -= delta.y;
                    force.z -= delta.z;
                    shflForce.x += delta.x;
                    shflForce.y += delta.y;
                    shflForce.z += delta.z;
#else // !USE_SYMMETRIC
                    force.x -= dEdR1.x;
                    force.y -= dEdR1.y;
                    force.z -= dEdR1.z;
                    shflForce.x += dEdR2.x;
                    shflForce.y += dEdR2.y;
                    shflForce.z += dEdR2.z;
#endif // end USE_SYMMETRIC
#endif
                    SHUFFLE_WARP_DATA
                    tj = (tj + 1) & (TILE_SIZE - 1);
                }
            }
            else
#endif
            {
                // We need to apply periodic boundary conditions separately for each interaction.
                unsigned int tj = tgx;
                for (j = 0; j < TILE_SIZE; j++) {
                    int atom2 = tbx+tj;
                    real4 posq2 = shflPosq;
                    real3 delta = make_real3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(delta)
#endif
                    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                    real invR = RSQRT(r2);
                    real r = r2*invR;
                    LOAD_ATOM2_PARAMETERS
                    atom2 = atomIndices[tbx+tj];
#ifdef USE_SYMMETRIC
                    real dEdR = 0.0f;
#else
                    real3 dEdR1 = make_real3(0);
                    real3 dEdR2 = make_real3(0);
#endif
#ifdef USE_EXCLUSIONS
                    bool isExcluded = (atom1 >= NUM_ATOMS || atom2 >= NUM_ATOMS);
#endif
                    real tempEnergy = 0.0f;
                    const real interactionScale = 1.0f;
                    COMPUTE_INTERACTION
                    energy += tempEnergy;
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
                    delta *= dEdR;
                    force.x -= delta.x;
                    force.y -= delta.y;
                    force.z -= delta.z;
                    shflForce.x += delta.x;
                    shflForce.y += delta.y;
                    shflForce.z += delta.z;
#else // !USE_SYMMETRIC
                    force.x -= dEdR1.x;
                    force.y -= dEdR1.y;
                    force.z -= dEdR1.z;
                    shflForce.x += dEdR2.x;
                    shflForce.y += dEdR2.y;
                    shflForce.z += dEdR2.z;
#endif // end USE_SYMMETRIC
#endif
                    SHUFFLE_WARP_DATA
                    tj = (tj + 1) & (TILE_SIZE - 1);
                }
            }

            // Write results.
#ifdef INCLUDE_FORCES
#ifdef USE_FAST_FORCE
            addFastForceAxis(atom1, force.x, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(atom1+PADDED_NUM_ATOMS, force.y, fastForce, longForceDirty, forceBuffers);
            addFastForceAxis(atom1+2*PADDED_NUM_ATOMS, force.z, fastForce, longForceDirty, forceBuffers);
#else
            atomicAdd(&forceBuffers[atom1], static_cast<unsigned long long>(realToFixedPoint(force.x)));
            atomicAdd(&forceBuffers[atom1+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.y)));
            atomicAdd(&forceBuffers[atom1+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(force.z)));
#endif
#ifdef USE_NEIGHBOR_LIST
            unsigned int atom2 = atomIndices[threadIdx.x];
#else
            unsigned int atom2 = y*TILE_SIZE + tgx;
#endif
            if (atom2 < PADDED_NUM_ATOMS) {
#ifdef USE_FAST_FORCE
                addFastForceAxis(atom2, shflForce.x, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(atom2+PADDED_NUM_ATOMS, shflForce.y, fastForce, longForceDirty, forceBuffers);
                addFastForceAxis(atom2+2*PADDED_NUM_ATOMS, shflForce.z, fastForce, longForceDirty, forceBuffers);
#else
                atomicAdd(&forceBuffers[atom2], static_cast<unsigned long long>(realToFixedPoint(shflForce.x)));
                atomicAdd(&forceBuffers[atom2+PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.y)));
                atomicAdd(&forceBuffers[atom2+2*PADDED_NUM_ATOMS], static_cast<unsigned long long>(realToFixedPoint(shflForce.z)));
#endif
            }
#endif
        }
        pos++;
    }
#endif
    
    // Third loop: single pairs that aren't part of a tile.
    
#if USE_NEIGHBOR_LIST
    const unsigned int numPairs = interactionCount[1];
    if (numPairs > maxSinglePairs)
        return; // There wasn't enough memory for the neighbor list.
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < numPairs; i += blockDim.x*gridDim.x) {
        int2 pair = singlePairs[i];
        int atom1 = pair.x;
        int atom2 = pair.y;
        real4 posq1 = posq[atom1];
        real4 posq2 = posq[atom2];
        real3 delta = make_real3(posq2.x-posq1.x, posq2.y-posq1.y, posq2.z-posq1.z);
#ifdef USE_PERIODIC
        APPLY_PERIODIC_TO_DELTA(delta)
#endif
        real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
        if (r2 < MAX_CUTOFF_SQUARED) {
            LOAD_ATOM1_PARAMETERS
            LOAD_ATOM2_PARAMETERS_FROM_GLOBAL
            real invR = RSQRT(r2);
            real r = r2*invR;
#ifdef USE_SYMMETRIC
            real dEdR = 0.0f;
#else
            real3 dEdR1 = make_real3(0);
            real3 dEdR2 = make_real3(0);
#endif
            bool hasExclusions = false;
            bool isExcluded = false;
            real tempEnergy = 0.0f;
            const real interactionScale = 1.0f;
            COMPUTE_INTERACTION
#ifdef INCLUDE_ENERGY
            energy += tempEnergy;
#endif
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
            real3 dEdR1 = delta*dEdR;
            real3 dEdR2 = -dEdR1;
#endif
#ifdef USE_FAST_FORCE
            saveSingleForce(atom1, -dEdR1, fastForce, longForceDirty, forceBuffers);
            saveSingleForce(atom2, -dEdR2, fastForce, longForceDirty, forceBuffers);
#else
            saveSingleForce(atom1, -dEdR1, forceBuffers);
            saveSingleForce(atom2, -dEdR2, forceBuffers);
#endif
#endif
        }
    }
#endif
#ifdef INCLUDE_ENERGY
    energyBuffer[blockIdx.x*blockDim.x+threadIdx.x] += energy;
#endif
    SAVE_DERIVATIVES
}
