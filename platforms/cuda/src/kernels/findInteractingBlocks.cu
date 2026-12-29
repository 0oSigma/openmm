#define GROUP_SIZE 128
#define BUFFER_SIZE 256

/**
 * To use half precision, we're supposed to include cuda_fp16.h.  Unfortunately,
 * it isn't included in the search path automatically, and there's no reliable
 * way to find where it's located on disk.  Instead we provide our own definitions
 * for the few symbols we need.
 */
struct __align__(2) __half {
    unsigned short x;
};
__device__ __half __float2half_ru(const float f) {
    __half h;
    asm("{cvt.rp.f16.f32 %0, %1;}" : "=h"(*reinterpret_cast<unsigned short *>(&h)) : "f"(f));
    return h;
}
__device__ float __half2float(const __half h) {
    float f;
    asm("{cvt.f32.f16 %0, %1;}" : "=f"(f) : "h"(*reinterpret_cast<const unsigned short *>(&h)));
    return f;
}
struct half3 {
    __device__ half3(real3 f) {
        // Round up so we'll err on the side of making the box a little too large.
        // This ensures interactions will never be missed.
        v[0] = __float2half_ru((float) f.x);
        v[1] = __float2half_ru((float) f.y);
        v[2] = __float2half_ru((float) f.z);
    }
    __device__ real3 toReal3() const {
        return make_real3(__half2float(v[0]), __half2float(v[1]), __half2float(v[2]));
    }
private:
    __half v[3];
};

/**
 * Check whether any atom has moved far enough to require rebuilding the neighbor list.
 */
extern "C" __global__ void checkDisplacement(const real4* __restrict__ posq, const real4* __restrict__ oldPositions,
        unsigned int* __restrict__ interactionCount, int* __restrict__ rebuildNeighborList, bool forceRebuild
#ifdef USE_DEVICE_BOX
        , const real4* __restrict__ deviceBox, const real4* __restrict__ lastNLBox
#endif
#ifdef USE_TOP2_DISP
        , unsigned long long* __restrict__ maxDisp
#endif
        ) {
    if (forceRebuild) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            rebuildNeighborList[0] = 1;
            interactionCount[0] = 0;
            interactionCount[1] = 0;
        }
        return;
    }
#if defined(USE_DEVICE_BOX) && defined(USE_PERIODIC)
    float boxSx = 1.0f, boxSy = 1.0f, boxSz = 1.0f;
    {
        real4 curBox = deviceBox[0];
        real4 prevBox = lastNLBox[0];
        if (curBox.x != prevBox.x || curBox.y != prevBox.y || curBox.z != prevBox.z) {
#ifdef USE_TOP2_DISP
            if (prevBox.x <= 0.0f || prevBox.y <= 0.0f || prevBox.z <= 0.0f) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    rebuildNeighborList[0] = 1;
                    interactionCount[0] = 0;
                    interactionCount[1] = 0;
                }
                return;
            }
            boxSx = (float)(curBox.x / prevBox.x);
            boxSy = (float)(curBox.y / prevBox.y);
            boxSz = (float)(curBox.z / prevBox.z);
            float sMin = fminf(boxSx, fminf(boxSy, boxSz));
            float sMax = fmaxf(boxSx, fmaxf(boxSy, boxSz));
            if (sMin < 0.90f || sMax > 1.10f || sMin * (float)PADDED_CUTOFF <= (float)(PADDED_CUTOFF - PADDING) + 0.001f) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    rebuildNeighborList[0] = 1;
                    interactionCount[0] = 0;
                    interactionCount[1] = 0;
                }
                return;
            }
#else
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                rebuildNeighborList[0] = 1;
                interactionCount[0] = 0;
                interactionCount[1] = 0;
            }
            return;
#endif
        }
    }
#endif
#ifdef USE_TOP2_DISP
    float t1 = 0.0f, t2 = 0.0f;
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < NUM_ATOMS; i += blockDim.x*gridDim.x) {
        real4 oldP = oldPositions[i];
        real4 curP = posq[i];
#if defined(USE_DEVICE_BOX) && defined(USE_PERIODIC)
        float dx = (float)curP.x - boxSx * (float)oldP.x;
        float dy = (float)curP.y - boxSy * (float)oldP.y;
        float dz = (float)curP.z - boxSz * (float)oldP.z;
#else
        float dx = (float)(oldP.x - curP.x);
        float dy = (float)(oldP.y - curP.y);
        float dz = (float)(oldP.z - curP.z);
#endif
        float d2 = dx*dx + dy*dy + dz*dz;
        if (!(d2 < 1e37f))
            d2 = 1e37f;
        if (d2 > t1) {
            t2 = t1;
            t1 = d2;
        }
        else if (d2 > t2) {
            t2 = d2;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o1 = __shfl_xor_sync(0xffffffff, t1, off);
        float o2 = __shfl_xor_sync(0xffffffff, t2, off);
        if (o1 > t1) {
            t2 = fmaxf(t1, o2);
            t1 = o1;
        }
        else {
            t2 = fmaxf(t2, o1);
        }
    }
    __shared__ float sTop1[8];
    __shared__ float sTop2[8];
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sTop1[warpId] = t1;
        sTop2[warpId] = t2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int numWarps = blockDim.x >> 5;
        float b1 = sTop1[0];
        float b2 = sTop2[0];
        for (int w = 1; w < numWarps; w++) {
            float w1 = sTop1[w];
            float w2 = sTop2[w];
            if (w1 > b1) {
                b2 = fmaxf(b1, w2);
                b1 = w1;
            }
            else if (w1 > b2) {
                b2 = w1;
            }
        }
        if (b1 > 0.0f) {
            unsigned int u1 = __float_as_uint(b1);
            unsigned int u2 = __float_as_uint(b2);
            unsigned long long oldVal = maxDisp[0];
            while (true) {
                unsigned int g1 = (unsigned int)(oldVal >> 32);
                unsigned int g2 = (unsigned int)(oldVal & 0xffffffffu);
                if (u1 <= g2)
                    break;
                unsigned int n1, n2;
                if (u1 > g1) {
                    n1 = u1;
                    n2 = (g1 > u2 ? g1 : u2);
                }
                else {
                    n1 = g1;
                    n2 = u1;
                }
                unsigned long long newVal = ((unsigned long long)n1 << 32) | (unsigned long long)n2;
                unsigned long long prev = atomicCAS(&maxDisp[0], oldVal, newVal);
                if (prev == oldVal)
                    break;
                oldVal = prev;
            }
        }
    }
#else
    const real maxDist2 = (real)(0.25 * PADDING * PADDING);
    bool rebuild = false;
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < NUM_ATOMS; i += blockDim.x*gridDim.x) {
        real4 delta = oldPositions[i]-posq[i];
        if (delta.x*delta.x + delta.y*delta.y + delta.z*delta.z > maxDist2) {
            rebuild = true;
            break;
        }
    }
    if (__any_sync(0xffffffff, rebuild)) {
        if ((threadIdx.x & 31) == 0) {
            rebuildNeighborList[0] = 1;
            interactionCount[0] = 0;
            interactionCount[1] = 0;
        }
    }
#endif
}

/**
 * Find a bounding box for the atoms in each block.
 */
extern "C" __global__ void findBlockBounds(int numAtoms,
#ifdef USE_DEVICE_BOX
        const real4* __restrict__ deviceBox, const real4* __restrict__ lastNLBox,
#else
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
#endif
        const real4* __restrict__ posq, real4* __restrict__ blockCenter, real4* __restrict__ blockBoundingBox, int* __restrict__ rebuildNeighborList,
        real2* __restrict__ blockSizeRange
#ifdef USE_TOP2_DISP
        , unsigned int* __restrict__ interactionCount, const unsigned long long* __restrict__ maxDisp
#endif
        ) {
#ifdef USE_TOP2_DISP
    if (rebuildNeighborList[0] == 0) {
        unsigned long long packed = maxDisp[0];
        float d1 = __uint_as_float((unsigned int)(packed >> 32));
        float d2 = __uint_as_float((unsigned int)(packed & 0xffffffffu));
        float effPad = (float)(0.9999f * PADDING);
#if defined(USE_DEVICE_BOX) && defined(USE_PERIODIC)
        real4 curBox = deviceBox[0];
        real4 prevBox = lastNLBox[0];
        if (curBox.x != prevBox.x || curBox.y != prevBox.y || curBox.z != prevBox.z) {
            float sMin = fminf((float)(curBox.x / prevBox.x), fminf((float)(curBox.y / prevBox.y), (float)(curBox.z / prevBox.z)));
            effPad = 0.9995f * (sMin * (float)PADDED_CUTOFF - (float)(PADDED_CUTOFF - PADDING));
        }
#endif
        if (sqrtf(d1) + sqrtf(d2) <= effPad)
            return;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            rebuildNeighborList[0] = 1;
            interactionCount[0] = 0;
            interactionCount[1] = 0;
        }
    }
#else
    if (rebuildNeighborList[0] == 0)
        return;
#endif
#ifdef USE_DEVICE_BOX
    real4 periodicBoxSize = deviceBox[0];
    real4 invPeriodicBoxSize = deviceBox[1];
    real4 periodicBoxVecX = deviceBox[2];
    real4 periodicBoxVecY = deviceBox[3];
    real4 periodicBoxVecZ = deviceBox[4];
#endif
    const int lane = threadIdx.x & 31;
    const int warpInBlock = threadIdx.x >> 5;
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int totalWarps = (blockDim.x * gridDim.x) >> 5;
    real minSize = (real)1e38f, maxSize = (real)0;
    for (int index = warpId; index < NUM_BLOCKS; index += totalWarps) {
        int base = index * TILE_SIZE;
        int atomIdx = min(base + lane, numAtoms - 1);
        real4 pos = posq[atomIdx];
#ifdef USE_PERIODIC
        if (lane == 0) {
            APPLY_PERIODIC_TO_POS(pos)
        }
        real4 refPos;
        refPos.x = __shfl_sync(0xffffffff, pos.x, 0);
        refPos.y = __shfl_sync(0xffffffff, pos.y, 0);
        refPos.z = __shfl_sync(0xffffffff, pos.z, 0);
        refPos.w = 0;
        if (lane > 0) {
            APPLY_PERIODIC_TO_POS_WITH_CENTER(pos, refPos)
        }
#endif
        real minX = pos.x, maxX = pos.x;
        real minY = pos.y, maxY = pos.y;
        real minZ = pos.z, maxZ = pos.z;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            minX = min(minX, __shfl_xor_sync(0xffffffff, minX, offset));
            maxX = max(maxX, __shfl_xor_sync(0xffffffff, maxX, offset));
            minY = min(minY, __shfl_xor_sync(0xffffffff, minY, offset));
            maxY = max(maxY, __shfl_xor_sync(0xffffffff, maxY, offset));
            minZ = min(minZ, __shfl_xor_sync(0xffffffff, minZ, offset));
            maxZ = max(maxZ, __shfl_xor_sync(0xffffffff, maxZ, offset));
        }
        real4 blockSize = make_real4((real)0.5f*(maxX - minX), (real)0.5f*(maxY - minY), (real)0.5f*(maxZ - minZ), 0);
        real4 center = make_real4((real)0.5f*(maxX + minX), (real)0.5f*(maxY + minY), (real)0.5f*(maxZ + minZ), 0);
        real4 delta = pos - center;
#ifdef USE_PERIODIC
        APPLY_PERIODIC_TO_DELTA(delta)
#endif
        real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            r2 = max(r2, __shfl_xor_sync(0xffffffff, r2, offset));
        }
        if (lane == 0) {
            center.w = sqrt(r2);
            blockBoundingBox[index] = blockSize;
            blockCenter[index] = center;
            real totalSize = max((real)1e-10f, blockSize.x + blockSize.y + blockSize.z);
            minSize = min(minSize, totalSize);
            maxSize = max(maxSize, totalSize);
        }
    }
    __shared__ real minBuffer[8], maxBuffer[8];
    if (lane == 0) {
        minBuffer[warpInBlock] = minSize;
        maxBuffer[warpInBlock] = maxSize;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        real bMin = minBuffer[0], bMax = maxBuffer[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) {
            bMin = min(bMin, minBuffer[w]);
            bMax = max(bMax, maxBuffer[w]);
        }
        blockSizeRange[blockIdx.x] = make_real2(bMin, bMax);
    }
}

/**
 * Compute size-bin keys and stably sort all blocks into 20 size bins in a single thread block.
 */
extern "C" __global__ void sortBlocksBySize(const real4* __restrict__ blockBoundingBox, unsigned int* __restrict__ sortedBlocks,
        const real2* __restrict__ blockSizeRange, int numSizes, const int* __restrict__ rebuildNeighborList
#ifdef USE_MORTON_TORUS
        , const real4* __restrict__ blockCenter,
#ifdef USE_DEVICE_BOX
        const real4* __restrict__ deviceBox,
#else
        real4 invPeriodicBoxSize,
#endif
        int* __restrict__ numCompactBlocks
#endif
        ) {
    if (rebuildNeighborList[0] == 0)
        return;

#ifdef USE_MORTON_TORUS
#ifdef USE_DEVICE_BOX
    real4 invPeriodicBoxSize = deviceBox[1];
#endif
    __shared__ real2 sizeRange;
    __shared__ real sMinW[16];
    __shared__ real sMaxW[16];
    __shared__ unsigned short warpBinCount[16][528];
    __shared__ unsigned short warpBinOffset[16][528];
    __shared__ unsigned int sBinBase[528];
    __shared__ unsigned int sWarpTotal[17];
#if NUM_BLOCKS <= 4096
    __shared__ unsigned short cachedBin[NUM_BLOCKS];
#endif
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warpId = tid >> 5;
    {
        real minS = (real)1e38f;
        real maxS = (real)0.0f;
        for (int i = tid; i < numSizes; i += 512) {
            real2 s = blockSizeRange[i];
            minS = min(minS, s.x);
            maxS = max(maxS, s.y);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            minS = min(minS, __shfl_xor_sync(0xffffffff, minS, off));
            maxS = max(maxS, __shfl_xor_sync(0xffffffff, maxS, off));
        }
        if (lane == 0) {
            sMinW[warpId] = minS;
            sMaxW[warpId] = maxS;
        }
    }
    unsigned short* flatBinCount = &warpBinCount[0][0];
    for (int idx = tid; idx < 8448; idx += 512)
        flatBinCount[idx] = 0;
    __syncthreads();
    if (warpId == 0) {
        real rMin = (lane < 16 ? sMinW[lane] : (real)1e38f);
        real rMax = (lane < 16 ? sMaxW[lane] : (real)0.0f);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            rMin = min(rMin, __shfl_xor_sync(0xffffffff, rMin, off));
            rMax = max(rMax, __shfl_xor_sync(0xffffffff, rMax, off));
        }
        if (lane == 0) {
            sizeRange.x = LOG(max((real)1e-10f, rMin));
            sizeRange.y = LOG(max((real)1e-10f, rMax));
        }
    }
    __syncthreads();

    const real compactLimit = (real)(0.95f * (PADDED_CUTOFF - PADDING));
    real rangeDiff = sizeRange.y - sizeRange.x;
    real scale16 = (rangeDiff > 0 ? (real)16.0f / rangeDiff : (real)0.0f);
    const int wStart = (int)((warpId * (long long)NUM_BLOCKS) / 16);
    const int wEnd = (int)(((warpId + 1) * (long long)NUM_BLOCKS) / 16);

    for (int base = wStart; base < wEnd; base += 32) {
        int i = base + lane;
        bool active = (i < wEnd);
        unsigned int activeMask = __ballot_sync(0xffffffff, active);
        if (active) {
            real4 box = blockBoundingBox[i];
            int bin;
            if (box.x <= compactLimit && box.y <= compactLimit && box.z <= compactLimit) {
                real4 pos = blockCenter[i];
                real fx = pos.x * invPeriodicBoxSize.x; fx -= floorf(fx); if (fx >= 1.0f) fx = 0.0f;
                real fy = pos.y * invPeriodicBoxSize.y; fy -= floorf(fy); if (fy >= 1.0f) fy = 0.0f;
                real fz = pos.z * invPeriodicBoxSize.z; fz -= floorf(fz); if (fz >= 1.0f) fz = 0.0f;
                unsigned int cx = (unsigned int)min(7, max(0, (int)(fx * 8.0f)));
                unsigned int cy = (unsigned int)min(7, max(0, (int)(fy * 8.0f)));
                unsigned int cz = (unsigned int)min(7, max(0, (int)(fz * 8.0f)));
                bin = (int)((cx << 6) | (cy << 3) | cz);
            }
            else {
                real size = LOG(max((real)1e-10f, box.x + box.y + box.z));
                int sbin = (int)((size - sizeRange.x) * scale16);
                sbin = max(0, min(sbin, 15));
                bin = 512 + sbin;
            }
#if NUM_BLOCKS <= 4096
            cachedBin[i] = (unsigned short)bin;
#endif
            unsigned int peers = __match_any_sync(activeMask, bin);
            if (lane == __ffs(peers) - 1)
                warpBinCount[warpId][bin] += (unsigned short)__popc(peers);
        }
    }
    __syncthreads();

    {
        unsigned int s = 0u;
        #pragma unroll
        for (int w = 0; w < 16; w++)
            s += (unsigned int)warpBinCount[w][tid];
        unsigned int val = s;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            unsigned int n = __shfl_up_sync(0xffffffff, val, off);
            if (lane >= off)
                val += n;
        }
        if (lane == 31)
            sWarpTotal[warpId] = val;
        sBinBase[tid] = val - s;
    }
    if (tid < 32) {
        unsigned int s = 0u;
        if (tid < 16) {
            #pragma unroll
            for (int w = 0; w < 16; w++)
                s += (unsigned int)warpBinCount[w][512 + tid];
        }
        unsigned int val = s;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            unsigned int n = __shfl_up_sync(0xffffffff, val, off);
            if (lane >= off)
                val += n;
        }
        if (tid == 15)
            sWarpTotal[16] = val;
        if (tid < 16)
            sBinBase[512 + tid] = val - s;
    }
    __syncthreads();

    if (warpId == 0) {
        unsigned int wt = (lane < 17 ? sWarpTotal[lane] : 0u);
        unsigned int val = wt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            unsigned int n = __shfl_up_sync(0xffffffff, val, off);
            if (lane >= off)
                val += n;
        }
        if (lane < 17)
            sWarpTotal[lane] = val - wt;
    }
    __syncthreads();

    {
        unsigned int off = sBinBase[tid] + sWarpTotal[warpId];
        numCompactBlocks[tid] = (int)off;
        #pragma unroll
        for (int w = 0; w < 16; w++) {
            warpBinOffset[w][tid] = (unsigned short)off;
            off += (unsigned int)warpBinCount[w][tid];
        }
    }
    if (tid < 16) {
        unsigned int off = sBinBase[512 + tid] + sWarpTotal[16];
        if (tid == 0)
            numCompactBlocks[512] = (int)off;
        #pragma unroll
        for (int w = 0; w < 16; w++) {
            warpBinOffset[w][512 + tid] = (unsigned short)off;
            off += (unsigned int)warpBinCount[w][512 + tid];
        }
    }
    __syncthreads();

    for (int base = wStart; base < wEnd; base += 32) {
        int i = base + lane;
        bool active = (i < wEnd);
        unsigned int activeMask = __ballot_sync(0xffffffff, active);
        if (active) {
            int bin;
#if NUM_BLOCKS <= 4096
            bin = (int)cachedBin[i];
#else
            real4 box = blockBoundingBox[i];
            if (box.x <= compactLimit && box.y <= compactLimit && box.z <= compactLimit) {
                real4 pos = blockCenter[i];
                real fx = pos.x * invPeriodicBoxSize.x; fx -= floorf(fx); if (fx >= 1.0f) fx = 0.0f;
                real fy = pos.y * invPeriodicBoxSize.y; fy -= floorf(fy); if (fy >= 1.0f) fy = 0.0f;
                real fz = pos.z * invPeriodicBoxSize.z; fz -= floorf(fz); if (fz >= 1.0f) fz = 0.0f;
                unsigned int cx = (unsigned int)min(7, max(0, (int)(fx * 8.0f)));
                unsigned int cy = (unsigned int)min(7, max(0, (int)(fy * 8.0f)));
                unsigned int cz = (unsigned int)min(7, max(0, (int)(fz * 8.0f)));
                bin = (int)((cx << 6) | (cy << 3) | cz);
            }
            else {
                real size = LOG(max((real)1e-10f, box.x + box.y + box.z));
                int sbin = (int)((size - sizeRange.x) * scale16);
                sbin = max(0, min(sbin, 15));
                bin = 512 + sbin;
            }
#endif
            unsigned int peers = __match_any_sync(activeMask, bin);
            int leader = __ffs(peers) - 1;
            int rank = __popc(peers & ((1u << lane) - 1));
            unsigned int basePos = 0u;
            if (lane == leader) {
                basePos = (unsigned int)warpBinOffset[warpId][bin];
                warpBinOffset[warpId][bin] = (unsigned short)(basePos + __popc(peers));
            }
            basePos = __shfl_sync(peers, basePos, leader);
            sortedBlocks[basePos + rank] = (((unsigned int)bin) << BIN_SHIFT) | (unsigned int)i;
        }
    }
#else
    __shared__ real2 sizeRange;
    __shared__ real sMinW[16];
    __shared__ real sMaxW[16];
    __shared__ unsigned int warpBinCount[16][20];
    __shared__ unsigned int warpBinOffset[16][20];
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    {
        real minS = (real)1e38f;
        real maxS = (real)0.0f;
        for (int i = tid; i < numSizes; i += 512) {
            real2 s = blockSizeRange[i];
            minS = min(minS, s.x);
            maxS = max(maxS, s.y);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            minS = min(minS, __shfl_xor_sync(0xffffffff, minS, off));
            maxS = max(maxS, __shfl_xor_sync(0xffffffff, maxS, off));
        }
        if (lane == 0) {
            sMinW[warpId] = minS;
            sMaxW[warpId] = maxS;
        }
    }
    if (tid < 320)
        (&warpBinCount[0][0])[tid] = 0u;
    __syncthreads();
    if (warpId == 0) {
        real rMin = (lane < 16 ? sMinW[lane] : (real)1e38f);
        real rMax = (lane < 16 ? sMaxW[lane] : (real)0.0f);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            rMin = min(rMin, __shfl_xor_sync(0xffffffff, rMin, off));
            rMax = max(rMax, __shfl_xor_sync(0xffffffff, rMax, off));
        }
        if (lane == 0) {
            sizeRange.x = LOG(max((real)1e-10f, rMin));
            sizeRange.y = LOG(max((real)1e-10f, rMax));
        }
    }
    __syncthreads();

    const int numSizeBins = 20;
    real rangeDiff = sizeRange.y - sizeRange.x;
    real scale = (rangeDiff > 0 ? numSizeBins/rangeDiff : 0);
    const int wStart = (int)((warpId * (long long)NUM_BLOCKS) / 16);
    const int wEnd = (int)(((warpId + 1) * (long long)NUM_BLOCKS) / 16);

    for (int base = wStart; base < wEnd; base += 32) {
        int i = base + lane;
        bool active = (i < wEnd);
        unsigned int activeMask = __ballot_sync(0xffffffff, active);
        if (active) {
            real4 box = blockBoundingBox[i];
            real size = LOG(max((real)1e-10f, box.x+box.y+box.z));
            int bin = (int)((size-sizeRange.x)*scale);
            bin = max(0, min(bin, numSizeBins-1));
            unsigned int peers = __match_any_sync(activeMask, bin);
            if (lane == __ffs(peers) - 1)
                warpBinCount[warpId][bin] += __popc(peers);
        }
    }
    __syncthreads();

    if (tid < 32) {
        unsigned int s = 0u;
        if (tid < 20) {
            #pragma unroll
            for (int w = 0; w < 16; w++)
                s += warpBinCount[w][tid];
        }
        unsigned int val = s;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            unsigned int n = __shfl_up_sync(0xffffffff, val, off);
            if (lane >= off)
                val += n;
        }
        if (tid < 20) {
            unsigned int off = val - s;
            #pragma unroll
            for (int w = 0; w < 16; w++) {
                warpBinOffset[w][tid] = off;
                off += warpBinCount[w][tid];
            }
        }
    }
    __syncthreads();

    for (int base = wStart; base < wEnd; base += 32) {
        int i = base + lane;
        bool active = (i < wEnd);
        unsigned int activeMask = __ballot_sync(0xffffffff, active);
        if (active) {
            real4 box = blockBoundingBox[i];
            real size = LOG(max((real)1e-10f, box.x+box.y+box.z));
            int bin = (int)((size-sizeRange.x)*scale);
            bin = max(0, min(bin, numSizeBins-1));
            unsigned int peers = __match_any_sync(activeMask, bin);
            int leader = __ffs(peers) - 1;
            int rank = __popc(peers & ((1u << lane) - 1));
            unsigned int basePos = 0;
            if (lane == leader) {
                basePos = warpBinOffset[warpId][bin];
                warpBinOffset[warpId][bin] = basePos + __popc(peers);
            }
            basePos = __shfl_sync(peers, basePos, leader);
            sortedBlocks[basePos + rank] = (((unsigned int) bin)<<BIN_SHIFT) + (unsigned int)i;
        }
    }
#endif
}

/**
 * Sort the data about bounding boxes so it can be accessed more efficiently in the next kernel.
 */
extern "C" __global__ void sortBoxData(const unsigned int* __restrict__ sortedBlocks, const real4* __restrict__ blockCenter,
        const real4* __restrict__ blockBoundingBox, real4* __restrict__ sortedBlockCenter, half3* __restrict__ sortedBlockBoundingBox,
#if defined(USE_LARGE_BLOCKS) || defined(USE_MORTON_TORUS)
        real4* __restrict__ largeBlockCenter, half3* __restrict__ largeBlockBoundingBox,
#ifdef USE_DEVICE_BOX
        const real4* __restrict__ deviceBox,
#else
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
#endif
#endif
        const real4* __restrict__ posq, const real4* __restrict__ oldPositions,
        unsigned int* __restrict__ interactionCount, int* __restrict__ rebuildNeighborList, bool forceRebuild
#ifdef USE_MORTON_TORUS
        , const int* __restrict__ cellOffsets
#endif
        ) {
    if (rebuildNeighborList[0] == 0)
        return;
#if (defined(USE_LARGE_BLOCKS) || defined(USE_MORTON_TORUS)) && defined(USE_DEVICE_BOX)
    real4 periodicBoxSize = deviceBox[0];
    real4 invPeriodicBoxSize = deviceBox[1];
    real4 periodicBoxVecX = deviceBox[2];
    real4 periodicBoxVecY = deviceBox[3];
    real4 periodicBoxVecZ = deviceBox[4];
#endif
#ifdef USE_MORTON_TORUS
    for (int i = threadIdx.x+blockIdx.x*blockDim.x; i < NUM_BLOCKS; i += blockDim.x*gridDim.x) {
        unsigned int index = sortedBlocks[i] & BLOCK_INDEX_MASK;
        sortedBlockCenter[i] = blockCenter[index];
        sortedBlockBoundingBox[i] = half3(trimTo3(blockBoundingBox[index]));
    }
    for (int c = threadIdx.x+blockIdx.x*blockDim.x; c < 512; c += blockDim.x*gridDim.x) {
        int cStart = cellOffsets[c];
        int cEnd = cellOffsets[c + 1];
        if (cStart < cEnd) {
            unsigned int idx0 = sortedBlocks[cStart] & BLOCK_INDEX_MASK;
            real4 refPos = blockCenter[idx0];
            real4 width0 = blockBoundingBox[idx0];
            real4 minPos = refPos - width0;
            real4 maxPos = refPos + width0;
            for (int j = cStart + 1; j < cEnd; j++) {
                unsigned int idx = sortedBlocks[j] & BLOCK_INDEX_MASK;
                real4 blockPos = blockCenter[idx];
                real4 width = blockBoundingBox[idx];
#ifdef USE_PERIODIC
                APPLY_PERIODIC_TO_POS_WITH_CENTER(blockPos, refPos)
#endif
                minPos = make_real4(min(minPos.x, blockPos.x-width.x), min(minPos.y, blockPos.y-width.y), min(minPos.z, blockPos.z-width.z), 0);
                maxPos = make_real4(max(maxPos.x, blockPos.x+width.x), max(maxPos.y, blockPos.y+width.y), max(maxPos.z, blockPos.z+width.z), 0);
            }
            largeBlockCenter[c] = 0.5f*(maxPos+minPos);
            largeBlockBoundingBox[c] = half3(trimTo3(0.5f*(maxPos-minPos)));
        }
        else {
            largeBlockCenter[c] = make_real4(0, 0, 0, 0);
            largeBlockBoundingBox[c] = half3(make_real3(0, 0, 0));
        }
    }
#elif defined(USE_LARGE_BLOCKS)
    __shared__ real4 sCenter[288];
    __shared__ real4 sBox[288];
    const int tid = threadIdx.x;
    for (int blockBase = blockIdx.x * 256; blockBase < NUM_BLOCKS; blockBase += gridDim.x * 256) {
        int i = blockBase + tid;
        if (i < NUM_BLOCKS) {
            unsigned int index = sortedBlocks[i] & BLOCK_INDEX_MASK;
            real4 c = blockCenter[index];
            real4 b = blockBoundingBox[index];
            sortedBlockCenter[i] = c;
            sortedBlockBoundingBox[i] = half3(trimTo3(b));
            sCenter[tid] = c;
            sBox[tid] = b;
        }
        if (tid < 31) {
            int hi = blockBase + 256 + tid;
            if (hi < NUM_BLOCKS) {
                unsigned int index = sortedBlocks[hi] & BLOCK_INDEX_MASK;
                sCenter[256 + tid] = blockCenter[index];
                sBox[256 + tid] = blockBoundingBox[index];
            }
        }
        __syncthreads();
        if (i < NUM_BLOCKS) {
            real4 minPos = sCenter[tid] - sBox[tid];
            real4 maxPos = sCenter[tid] + sBox[tid];
            int count = min(32, NUM_BLOCKS - i);
            for (int j = 1; j < count; j++) {
                real4 blockPos = sCenter[tid + j];
                real4 width = sBox[tid + j];
#ifdef USE_PERIODIC
                real4 center = 0.5f*(maxPos+minPos);
                APPLY_PERIODIC_TO_POS_WITH_CENTER(blockPos, center)
#endif
                minPos = make_real4(min(minPos.x, blockPos.x-width.x), min(minPos.y, blockPos.y-width.y), min(minPos.z, blockPos.z-width.z), 0);
                maxPos = make_real4(max(maxPos.x, blockPos.x+width.x), max(maxPos.y, blockPos.y+width.y), max(maxPos.z, blockPos.z+width.z), 0);
            }
            largeBlockCenter[i] = 0.5f*(maxPos+minPos);
            largeBlockBoundingBox[i] = half3(trimTo3(0.5f*(maxPos-minPos)));
        }
        __syncthreads();
    }
#else
    for (int i = threadIdx.x+blockIdx.x*blockDim.x; i < NUM_BLOCKS; i += blockDim.x*gridDim.x) {
        unsigned int index = sortedBlocks[i] & BLOCK_INDEX_MASK;
        sortedBlockCenter[i] = blockCenter[index];
        sortedBlockBoundingBox[i] = half3(trimTo3(blockBoundingBox[index]));
    }
#endif
}

__device__ int saveSinglePairs(int x, int* atoms, int* flags, int length, unsigned int maxSinglePairs, unsigned int* singlePairCount, int2* singlePairs, int* sumBuffer, volatile unsigned int& pairStartIndex) {
    // Record interactions that should be computed as single pairs rather than in blocks.
    
    const int indexInWarp = threadIdx.x%32;
    int sum = 0;
    #pragma unroll 8 // (GROUP_SIZE / TILE_SIZE)
    for (int i = indexInWarp; i < length; i += 32) {
        int count = __popc(flags[i]);
        sum += (count <= MAX_BITS_FOR_PAIRS ? count : 0);
    }
    for (int i = 1; i < 32; i *= 2) {
        int n = __shfl_up_sync(0xffffffff, sum, i);
        if (indexInWarp >= i)
            sum += n;
    }
    int totalPairs = __shfl_sync(0xffffffff, sum, 31);
    if (totalPairs == 0)
        return length;
    unsigned int pStart = 0u;
    if (indexInWarp == 31)
        pStart = atomicAdd(singlePairCount, (unsigned int) totalPairs);
    pStart = __shfl_sync(0xffffffff, pStart, 31);
    int prevSum = __shfl_up_sync(0xffffffff, sum, 1);
    unsigned int pairIndex = pStart + (indexInWarp > 0 ? prevSum : 0);
    for (int i = indexInWarp; i < length; i += 32) {
        int count = __popc(flags[i]);
        if (count <= MAX_BITS_FOR_PAIRS && pairIndex+count <= maxSinglePairs) {
            int f = flags[i];
            while (f != 0) {
                singlePairs[pairIndex] = make_int2(atoms[i], x*TILE_SIZE+__ffs(f)-1);
                f &= f-1;
                pairIndex++;
            }
        }
    }
    
    // Compact the remaining interactions.
    
    const int warpMask = (1<<indexInWarp)-1;
    int numCompacted = 0;
    for (int start = 0; start < length; start += 32) {
        int i = start+indexInWarp;
        int atom = atoms[i];
        int flag = flags[i];
        bool include = (i < length && __popc(flags[i]) > MAX_BITS_FOR_PAIRS);
        int includeFlags = BALLOT(include);
        if (include) {
            int index = numCompacted+__popc(includeFlags&warpMask);
            atoms[index] = atom;
            flags[index] = flag;
        }
        numCompacted += __popc(includeFlags);
    }
    return numCompacted;
}

/**
 * Compare the bounding boxes for each pair of atom blocks (comprised of 32 atoms each), forming a tile. If the two
 * atom blocks are sufficiently far apart, mark them as non-interacting. There are two stages in the algorithm.
 *
 * STAGE 1:
 *
 * A coarse grained atom block against interacting atom block neighbour list is constructed. 
 *
 * Each warp first loads in some block X of interest. Each thread within the warp then loads 
 * in a different atom block Y. If Y has exclusions with X, then Y is not processed.  If the bounding boxes 
 * of the two atom blocks are within the cutoff distance, then the two atom blocks are considered to be
 * interacting and Y is added to the buffer for X.
 *
 * STAGE 2:
 *
 * A fine grained atom block against interacting atoms neighbour list is constructed.
 *
 * The warp loops over atom blocks Y that were found to (possibly) interact with atom block X.  Each thread
 * in the warp loops over the 32 atoms in X and compares their positions to one particular atom from block Y.
 * If it finds one closer than the cutoff distance, the atom is added to the list of atoms interacting with block X.
 * This continues until the buffer fills up, at which point the results are written to global memory.
 *
 * [in] periodicBoxSize        - size of the rectangular periodic box
 * [in] invPeriodicBoxSize     - inverse of the periodic box
 * [in] blockCenter            - the center of each bounding box
 * [in] blockBoundingBox       - bounding box of each atom block
 * [out] interactionCount      - total number of tiles that have interactions
 * [out] interactingTiles      - set of blocks that have interactions
 * [out] interactingAtoms      - a list of atoms that interact with each atom block
 * [in] posq                   - x,y,z coordinates of each atom and charge q
 * [in] maxTiles               - maximum number of tiles to process, used for multi-GPUs
 * [in] startBlockIndex        - first block to process, used for multi-GPUs,
 * [in] numBlocks              - total number of atom blocks
 * [in] sortedBlocks           - a sorted list of atom blocks based on volume
 * [in] sortedBlockCenter      - sorted centers, duplicated for fast access to avoid indexing
 * [in] sortedBlockBoundingBox - sorted bounding boxes, duplicated for fast access
 * [in] exclusionIndices       - maps into exclusionRowIndices with the starting position for a given atom
 * [in] exclusionRowIndices    - stores the a continuous list of exclusions
 *           eg: block 0 is excluded from atom 3,5,6
 *               block 1 is excluded from atom 3,4
 *               block 2 is excluded from atom 1,3,5,6
 *              exclusionIndices[0][3][5][8]
 *           exclusionRowIndices[3][5][6][3][4][1][3][5][6]
 *                         index 0  1  2  3  4  5  6  7  8 
 * [out] oldPos                - stores the positions of the atoms in which this neighbourlist was built on
 *                             - this is used to decide when to rebuild a neighbourlist
 * [in] rebuildNeighbourList   - whether or not to execute this kernel
 *
 */
extern "C" __global__ __launch_bounds__(GROUP_SIZE,6) void findBlocksWithInteractions(
#ifdef USE_DEVICE_BOX
        const real4* __restrict__ deviceBox, real4* __restrict__ lastNLBox,
#else
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
#endif
        unsigned int* __restrict__ interactionCount, int* __restrict__ interactingTiles, unsigned int* __restrict__ interactingAtoms,
        int2* __restrict__ singlePairs, const real4* __restrict__ posq, unsigned int maxTiles, unsigned int maxSinglePairs, unsigned int startBlockIndex,
        unsigned int numBlocks, unsigned int* __restrict__ sortedBlocks, const real4* __restrict__ sortedBlockCenter, const half3* __restrict__ sortedBlockBoundingBox,
#if defined(USE_LARGE_BLOCKS) || defined(USE_MORTON_TORUS)
        real4* __restrict__ largeBlockCenter, half3* __restrict__ largeBlockBoundingBox,
#endif
        const unsigned int* __restrict__ exclusionIndices, const unsigned int* __restrict__ exclusionRowIndices,
        real4* __restrict__ oldPositions, const int* __restrict__ rebuildNeighborList
#ifdef USE_MORTON_TORUS
        , const int* __restrict__ numCompactBlocks
#endif
        ) {

    if (rebuildNeighborList[0] == 0)
        return; // The neighbor list doesn't need to be rebuilt.
#ifdef USE_DEVICE_BOX
    real4 periodicBoxSize = deviceBox[0];
    real4 invPeriodicBoxSize = deviceBox[1];
    real4 periodicBoxVecX = deviceBox[2];
    real4 periodicBoxVecY = deviceBox[3];
    real4 periodicBoxVecZ = deviceBox[4];
#endif

    const int indexInWarp = threadIdx.x%32;
    const int warpStart = threadIdx.x-indexInWarp;
    const int totalWarps = blockDim.x*gridDim.x/32;
    const int warpIndex = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int warpMask = (1<<indexInWarp)-1;
    __shared__ int workgroupBuffer[BUFFER_SIZE*(GROUP_SIZE/32)];
    __shared__ int workgroupFlagsBuffer[BUFFER_SIZE*(GROUP_SIZE/32)];
    __shared__ int warpExclusions[MAX_EXCLUSIONS*(GROUP_SIZE/32)];
    __shared__ real4 posBuffer[GROUP_SIZE];
    __shared__ volatile unsigned int workgroupTileIndex[GROUP_SIZE/32];
    __shared__ unsigned int workgroupPairStartIndex[GROUP_SIZE/32];
#ifdef USE_MORTON_TORUS
    __shared__ int workgroupCandBuf[32*(GROUP_SIZE/32)];
    __shared__ unsigned short workgroupRangeStart[64*(GROUP_SIZE/32)];
    __shared__ unsigned short workgroupRangeEnd[64*(GROUP_SIZE/32)];
    int* candBuf = workgroupCandBuf + 32*(warpStart/32);
    unsigned short* rStartBuf = workgroupRangeStart + 64*(warpStart/32);
    unsigned short* rEndBuf = workgroupRangeEnd + 64*(warpStart/32);
#endif
    int* sumBuffer = (int*) posBuffer; // Reuse the same buffer to save memory
    int* buffer = workgroupBuffer+BUFFER_SIZE*(warpStart/32);
    int* flagsBuffer = workgroupFlagsBuffer+BUFFER_SIZE*(warpStart/32);
    int* exclusionsForX = warpExclusions+MAX_EXCLUSIONS*(warpStart/32);
    volatile unsigned int& tileStartIndex = workgroupTileIndex[warpStart/32];
    volatile unsigned int& pairStartIndex = workgroupPairStartIndex[warpStart/32];

    // Loop over blocks.
    
    for (int wItem = warpIndex; wItem < (int)(numBlocks * WARPS_PER_BLOCK); wItem += totalWarps) {
        int block1 = startBlockIndex + (int)numBlocks - 1 - (wItem / WARPS_PER_BLOCK);
#if WARPS_PER_BLOCK > 1
        int subWarp = wItem % WARPS_PER_BLOCK;
#else
        const int subWarp = 0;
#endif
        // Load data for this block.  Note that all threads in a warp are processing the same block.
        
        unsigned int sb1 = sortedBlocks[block1];
        int x = sb1 & BLOCK_INDEX_MASK;
        real4 blockCenterX = sortedBlockCenter[block1];
        real3 blockSizeX = sortedBlockBoundingBox[block1].toReal3();
        real rX = PADDED_CUTOFF + blockCenterX.w + (real)1e-4f;
        real rX2 = rX * rX;
        int neighborsInBuffer = 0;
        real4 pos1 = posq[x*TILE_SIZE+indexInWarp];
#ifdef USE_PERIODIC
        const bool singlePeriodicCopy = (0.5f*periodicBoxSize.x-blockSizeX.x >= PADDED_CUTOFF &&
                                         0.5f*periodicBoxSize.y-blockSizeX.y >= PADDED_CUTOFF &&
                                         0.5f*periodicBoxSize.z-blockSizeX.z >= PADDED_CUTOFF);
        if (singlePeriodicCopy) {
            // The box is small enough that we can just translate all the atoms into a single periodic
            // box, then skip having to apply periodic boundary conditions later.
            
            APPLY_PERIODIC_TO_POS_WITH_CENTER(pos1, blockCenterX)
        }
#endif
        pos1.w = 0.5f * (pos1.x * pos1.x + pos1.y * pos1.y + pos1.z * pos1.z);
        posBuffer[threadIdx.x] = pos1;

        // Load exclusion data for block x.
        
        const int exclusionStart = exclusionRowIndices[x];
        const int exclusionEnd = exclusionRowIndices[x+1];
        const int numExclusions = exclusionEnd-exclusionStart;
        #pragma unroll 4 // (MAX_EXCLUSIONS)
        for (int j = indexInWarp; j < numExclusions; j += 32)
            exclusionsForX[j] = exclusionIndices[exclusionStart+j];
        if (MAX_EXCLUSIONS > 32)
            __syncwarp();
        
        // Loop over atom blocks to search for neighbors.  The threads in a warp compare block1 against 32
        // other blocks in parallel.

#ifdef USE_MORTON_TORUS
        const int numCompact = (startBlockIndex == 0 && numBlocks == NUM_BLOCKS ? numCompactBlocks[512] : 0);
        int rangeCount = 0;
        int candCount = 0;
        int c1 = (int)(sb1 >> BIN_SHIFT);
        int numCellSteps = 0;
        if (block1 < numCompact) {
            if (subWarp == 0) {
                int ownEnd = numCompactBlocks[c1 + 1];
                if (block1 + 1 < ownEnd) {
                    if (indexInWarp == 0) {
                        rStartBuf[rangeCount] = (unsigned short)(block1 + 1);
                        rEndBuf[rangeCount] = (unsigned short)ownEnd;
                    }
                    rangeCount++;
                }
            }
            if (numCompact < NUM_BLOCKS) {
                int rLen = NUM_BLOCKS - numCompact;
                int sStart = numCompact + (subWarp * rLen) / WARPS_PER_BLOCK;
                int sEnd = numCompact + ((subWarp + 1) * rLen) / WARPS_PER_BLOCK;
                if (sStart < sEnd) {
                    if (indexInWarp == 0) {
                        rStartBuf[rangeCount] = (unsigned short)sStart;
                        rEndBuf[rangeCount] = (unsigned short)sEnd;
                    }
                    rangeCount++;
                }
            }
            int halfCount = (c1 < 256 ? 256 : 255);
            numCellSteps = (halfCount - subWarp + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        }
        else {
            int rLen = NUM_BLOCKS - (block1 + 1);
            if (rLen > 0) {
                int sStart = (block1 + 1) + (subWarp * rLen) / WARPS_PER_BLOCK;
                int sEnd = (block1 + 1) + ((subWarp + 1) * rLen) / WARPS_PER_BLOCK;
                if (sStart < sEnd) {
                    if (indexInWarp == 0) {
                        rStartBuf[rangeCount] = (unsigned short)sStart;
                        rEndBuf[rangeCount] = (unsigned short)sEnd;
                    }
                    rangeCount++;
                }
            }
        }
        __syncwarp();

        int loopLimit = (numCellSteps > 0 ? numCellSteps : 1);
        for (int stepBase = 0; stepBase < loopLimit; stepBase += 32) {
            if (stepBase < numCellSteps) {
                int step = stepBase + indexInWarp;
                bool passCell = false;
                int c2Start = 0, c2End = 0;
                if (step < numCellSteps) {
                    int offset = step * WARPS_PER_BLOCK + subWarp + 1;
                    int c2 = (c1 + offset) & 511;
                    c2Start = numCompactBlocks[c2];
                    c2End = numCompactBlocks[c2 + 1];
                    if (c2Start < c2End) {
                        real4 cellCenter = largeBlockCenter[c2];
                        real3 cellSize = largeBlockBoundingBox[c2].toReal3();
                        real4 cDelta = blockCenterX - cellCenter;
#ifdef USE_PERIODIC
                        APPLY_PERIODIC_TO_DELTA(cDelta)
#endif
                        cDelta.x = max(0.0f, fabs(cDelta.x) - blockSizeX.x - cellSize.x);
                        cDelta.y = max(0.0f, fabs(cDelta.y) - blockSizeX.y - cellSize.y);
                        cDelta.z = max(0.0f, fabs(cDelta.z) - blockSizeX.z - cellSize.z);
                        passCell = (cDelta.x*cDelta.x + cDelta.y*cDelta.y + cDelta.z*cDelta.z < PADDED_CUTOFF_SQUARED);
                    }
                }
                unsigned int passMask = (unsigned int)BALLOT(passCell);
                if (passCell) {
                    int slot = rangeCount + __popc(passMask & (unsigned int)warpMask);
                    rStartBuf[slot] = (unsigned short)c2Start;
                    rEndBuf[slot] = (unsigned short)c2End;
                }
                rangeCount += __popc(passMask);
                __syncwarp();
            }
            bool isLast = (stepBase + 32 >= numCellSteps);
            if (rangeCount < 32 && !(isLast && (rangeCount > 0 || candCount > 0)))
                continue;

            int rIdx = 0;
            int curPos = (rangeCount > 0 ? (int)rStartBuf[0] : 0);
            int curEnd = (rangeCount > 0 ? (int)rEndBuf[0] : 0);
            while (true) {
                while (candCount < 32 && rIdx < rangeCount) {
                    int take = min(32 - candCount, curEnd - curPos);
                    if (indexInWarp < take)
                        candBuf[candCount + indexInWarp] = curPos + indexInWarp;
                    candCount += take;
                    curPos += take;
                    if (curPos >= curEnd) {
                        rIdx++;
                        if (rIdx < rangeCount) {
                            curPos = (int)rStartBuf[rIdx];
                            curEnd = (int)rEndBuf[rIdx];
                        }
                    }
                }
                if (candCount == 0 || (candCount < 32 && !isLast))
                    break;
                int batchCount = candCount;
                candCount = 0;
                __syncwarp();

                int block2 = (indexInWarp < batchCount ? candBuf[indexInWarp] : -1);
                bool includeBlock2 = (block2 >= 0);
                real4 s1BlockCenterY = make_real4(0, 0, 0, 0);
                int s1Y = 0;
                if (includeBlock2) {
                    s1BlockCenterY = sortedBlockCenter[block2];
                    real3 blockSizeY = sortedBlockBoundingBox[block2].toReal3();
                    real4 blockDelta = blockCenterX-s1BlockCenterY;
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(blockDelta)
#endif
                    includeBlock2 &= (blockDelta.x*blockDelta.x+blockDelta.y*blockDelta.y+blockDelta.z*blockDelta.z < (PADDED_CUTOFF+blockCenterX.w+s1BlockCenterY.w)*(PADDED_CUTOFF+blockCenterX.w+s1BlockCenterY.w));
                    blockDelta.x = max(0.0f, fabs(blockDelta.x)-blockSizeX.x-blockSizeY.x);
                    blockDelta.y = max(0.0f, fabs(blockDelta.y)-blockSizeX.y-blockSizeY.y);
                    blockDelta.z = max(0.0f, fabs(blockDelta.z)-blockSizeX.z-blockSizeY.z);
                    includeBlock2 &= (blockDelta.x*blockDelta.x+blockDelta.y*blockDelta.y+blockDelta.z*blockDelta.z < PADDED_CUTOFF_SQUARED);
                    if (includeBlock2) {
                        s1Y = sortedBlocks[block2] & BLOCK_INDEX_MASK;
                        #pragma unroll 4 // (MAX_EXCLUSIONS)
                        for (int k = 0; k < numExclusions; k++)
                            includeBlock2 &= (exclusionsForX[k] != s1Y);
                    }
                }

                // Loop over any blocks we identified as potentially containing neighbors.

                int includeBlockFlags = BALLOT(includeBlock2);
                while (includeBlockFlags != 0) {
                    int i = __ffs(includeBlockFlags)-1;
                    includeBlockFlags &= includeBlockFlags-1;
                    int y = __shfl_sync(0xffffffff, s1Y, i);

                    // Check each atom in block Y for interactions.

                    real4 blockCenterY;
                    blockCenterY.x = __shfl_sync(0xffffffff, s1BlockCenterY.x, i);
                    blockCenterY.y = __shfl_sync(0xffffffff, s1BlockCenterY.y, i);
                    blockCenterY.z = __shfl_sync(0xffffffff, s1BlockCenterY.z, i);
                    blockCenterY.w = __shfl_sync(0xffffffff, s1BlockCenterY.w, i);
                    real3 atomDelta = trimTo3(posBuffer[warpStart+indexInWarp])-trimTo3(blockCenterY);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(atomDelta)
#endif
                    unsigned int atomFlags = (unsigned int)BALLOT(atomDelta.x*atomDelta.x+atomDelta.y*atomDelta.y+atomDelta.z*atomDelta.z < (PADDED_CUTOFF+blockCenterY.w)*(PADDED_CUTOFF+blockCenterY.w));
                    if (atomFlags == 0u)
                        continue;

                    int atom2 = y*TILE_SIZE+indexInWarp;
                    real4 pos2 = posq[atom2];
                    bool atom2Near = true;
#ifdef USE_PERIODIC
                    if (singlePeriodicCopy) {
                        APPLY_PERIODIC_TO_POS_WITH_CENTER(pos2, blockCenterX)
                        real dx2 = pos2.x - blockCenterX.x;
                        real dy2 = pos2.y - blockCenterX.y;
                        real dz2 = pos2.z - blockCenterX.z;
                        atom2Near = (atom2 < NUM_ATOMS && (dx2*dx2 + dy2*dy2 + dz2*dz2 < rX2));
                        if (!__any_sync(0xffffffff, atom2Near))
                            continue;
                    }
#endif
                    pos2.w = 0.5f * (pos2.x * pos2.x + pos2.y * pos2.y + pos2.z * pos2.z);

                    int interacts = 0;
                    if (atom2 < NUM_ATOMS && atom2Near) {
#ifdef USE_PERIODIC
                        if (!singlePeriodicCopy) {
                            unsigned int af = atomFlags;
                            while (af != 0u) {
                                int j = __ffs(af) - 1;
                                af &= af - 1u;
                                real3 delta = trimTo3(pos2)-trimTo3(posBuffer[warpStart+j]);
                                APPLY_PERIODIC_TO_DELTA(delta)
                                interacts |= (delta.x*delta.x+delta.y*delta.y+delta.z*delta.z < PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                            }
                        }
                        else {
#endif
                            if (atomFlags & 0x000000ffu) {
                                #pragma unroll
                                for (int j = 0; j < 8; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0x0000ff00u) {
                                #pragma unroll
                                for (int j = 8; j < 16; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0x00ff0000u) {
                                #pragma unroll
                                for (int j = 16; j < 24; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0xff000000u) {
                                #pragma unroll
                                for (int j = 24; j < 32; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
#ifdef USE_PERIODIC
                        }
#endif
                    }

                    // Add any interacting atoms to the buffer.

                    int includeAtomFlags = BALLOT(interacts);
                    if (interacts) {
                        int index = neighborsInBuffer+__popc(includeAtomFlags&warpMask);
                        buffer[index] = atom2;
                        flagsBuffer[index] = interacts;
                    }
                    neighborsInBuffer += __popc(includeAtomFlags);
                    if (neighborsInBuffer > BUFFER_SIZE-TILE_SIZE) {
                        // Store the new tiles to memory.

#if MAX_BITS_FOR_PAIRS > 0
                        neighborsInBuffer = saveSinglePairs(x, buffer, flagsBuffer, neighborsInBuffer, maxSinglePairs, &interactionCount[1], singlePairs, sumBuffer+warpStart, pairStartIndex);
#endif
                        unsigned int tilesToStore = neighborsInBuffer/TILE_SIZE;
                        if (tilesToStore > 0) {
                            if (indexInWarp == 0)
                                tileStartIndex = atomicAdd(&interactionCount[0], tilesToStore);
                            unsigned int newTileStartIndex = tileStartIndex;
                            if (newTileStartIndex+tilesToStore <= maxTiles) {
                                if (indexInWarp < tilesToStore)
                                    interactingTiles[newTileStartIndex+indexInWarp] = x;
                                #pragma unroll 8 // (GROUP_SIZE / TILE_SIZE)
                                for (int j = 0; j < tilesToStore; j++)
                                    interactingAtoms[(newTileStartIndex+j)*TILE_SIZE+indexInWarp] = buffer[indexInWarp+j*TILE_SIZE];
                            }
                            if (indexInWarp+TILE_SIZE*tilesToStore < BUFFER_SIZE) {
                                buffer[indexInWarp] = buffer[indexInWarp+TILE_SIZE*tilesToStore];
                                flagsBuffer[indexInWarp] = flagsBuffer[indexInWarp+TILE_SIZE*tilesToStore];
                            }
                            neighborsInBuffer -= TILE_SIZE*tilesToStore;
                        }
                    }
                }
            }
            rangeCount = 0;
        }
#else
        int rangeStarts[1], rangeEnds[1];
        int numRanges;
        {
            rangeStarts[0] = block1 + 1;
            rangeEnds[0] = NUM_BLOCKS;
            numRanges = 1;
        }

        for (int rangeIdx = 0; rangeIdx < numRanges; rangeIdx++) {
            int rStart = rangeStarts[rangeIdx];
            int rEnd = rangeEnds[rangeIdx];
#if WARPS_PER_BLOCK > 1
            if (rStart < rEnd) {
                int rLen = rEnd - rStart;
                int sStart = rStart + (subWarp * rLen) / WARPS_PER_BLOCK;
                int sEnd = rStart + ((subWarp + 1) * rLen) / WARPS_PER_BLOCK;
                rStart = sStart;
                rEnd = sEnd;
            }
#endif
            if (rStart >= rEnd)
                continue;
#ifdef USE_LARGE_BLOCKS
            int largeBlockFlags = 0;
            int loadedLargeBlocks = 0;
#endif
            for (int block2Base = rStart; block2Base < rEnd; block2Base += 32) {
#ifdef USE_LARGE_BLOCKS
                if (loadedLargeBlocks == 0) {
                    // Check the next set of large blocks.

                    int largeBlockIndex = block2Base + 32*indexInWarp;
                    bool includeLargeBlock = false;
                    if (largeBlockIndex < rEnd) {
                        real4 largeCenter = largeBlockCenter[largeBlockIndex];
                        real3 largeSize = largeBlockBoundingBox[largeBlockIndex].toReal3();
                        real4 blockDelta = blockCenterX-largeCenter;
#ifdef USE_PERIODIC
                        APPLY_PERIODIC_TO_DELTA(blockDelta)
#endif
                        blockDelta.x = max(0.0f, fabs(blockDelta.x)-blockSizeX.x-largeSize.x);
                        blockDelta.y = max(0.0f, fabs(blockDelta.y)-blockSizeX.y-largeSize.y);
                        blockDelta.z = max(0.0f, fabs(blockDelta.z)-blockSizeX.z-largeSize.z);
                        includeLargeBlock = (blockDelta.x*blockDelta.x+blockDelta.y*blockDelta.y+blockDelta.z*blockDelta.z < PADDED_CUTOFF_SQUARED);
#ifdef TRICLINIC
                        // The calculation to find the nearest periodic copy is only guaranteed to work if the nearest copy is less than half a box width away.
                        // If there's any possibility we might have missed it, do a detailed check.

                        if (periodicBoxSize.z/2-blockSizeX.z-largeSize.z < PADDED_CUTOFF || periodicBoxSize.y/2-blockSizeX.y-largeSize.y < PADDED_CUTOFF)
                            includeLargeBlock = true;
#endif
                    }
                    largeBlockFlags = BALLOT(includeLargeBlock);
                    loadedLargeBlocks = 32;
                }
                loadedLargeBlocks--;
                if ((largeBlockFlags&1) == 0) {
                    // None of the next 32 blocks interact with block 1.

                    largeBlockFlags >>= 1;
                    continue;
                }
                largeBlockFlags >>= 1;
#endif
                int block2 = block2Base+indexInWarp;
                bool includeBlock2 = (block2 < rEnd);
                bool forceInclude = false;
                real4 s1BlockCenterY = make_real4(0, 0, 0, 0);
                int s1Y = 0;
                if (includeBlock2) {
                    s1BlockCenterY = sortedBlockCenter[block2];
                    real3 blockSizeY = sortedBlockBoundingBox[block2].toReal3();
                    real4 blockDelta = blockCenterX-s1BlockCenterY;
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(blockDelta)
#endif
                    includeBlock2 &= (blockDelta.x*blockDelta.x+blockDelta.y*blockDelta.y+blockDelta.z*blockDelta.z < (PADDED_CUTOFF+blockCenterX.w+s1BlockCenterY.w)*(PADDED_CUTOFF+blockCenterX.w+s1BlockCenterY.w));
                    blockDelta.x = max(0.0f, fabs(blockDelta.x)-blockSizeX.x-blockSizeY.x);
                    blockDelta.y = max(0.0f, fabs(blockDelta.y)-blockSizeX.y-blockSizeY.y);
                    blockDelta.z = max(0.0f, fabs(blockDelta.z)-blockSizeX.z-blockSizeY.z);
                    includeBlock2 &= (blockDelta.x*blockDelta.x+blockDelta.y*blockDelta.y+blockDelta.z*blockDelta.z < PADDED_CUTOFF_SQUARED);
#ifdef TRICLINIC
                    // The calculation to find the nearest periodic copy is only guaranteed to work if the nearest copy is less than half a box width away.
                    // If there's any possibility we might have missed it, do a detailed check.

                    if (periodicBoxSize.z/2-blockSizeX.z-blockSizeY.z < PADDED_CUTOFF || periodicBoxSize.y/2-blockSizeX.y-blockSizeY.y < PADDED_CUTOFF)
                        includeBlock2 = forceInclude = true;
#endif
                    if (includeBlock2) {
                        s1Y = sortedBlocks[block2] & BLOCK_INDEX_MASK;
                        #pragma unroll 4 // (MAX_EXCLUSIONS)
                        for (int k = 0; k < numExclusions; k++)
                            includeBlock2 &= (exclusionsForX[k] != s1Y);
                    }
                }
                
                // Loop over any blocks we identified as potentially containing neighbors.
                
                int includeBlockFlags = BALLOT(includeBlock2);
                int forceIncludeFlags = BALLOT(forceInclude);
                while (includeBlockFlags != 0) {
                    int i = __ffs(includeBlockFlags)-1;
                    includeBlockFlags &= includeBlockFlags-1;
                    forceInclude = (forceIncludeFlags>>i) & 1;
                    int y = __shfl_sync(0xffffffff, s1Y, i);

                    // Check each atom in block Y for interactions.

                    real4 blockCenterY;
                    blockCenterY.x = __shfl_sync(0xffffffff, s1BlockCenterY.x, i);
                    blockCenterY.y = __shfl_sync(0xffffffff, s1BlockCenterY.y, i);
                    blockCenterY.z = __shfl_sync(0xffffffff, s1BlockCenterY.z, i);
                    blockCenterY.w = __shfl_sync(0xffffffff, s1BlockCenterY.w, i);
                    real3 atomDelta = trimTo3(posBuffer[warpStart+indexInWarp])-trimTo3(blockCenterY);
#ifdef USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(atomDelta)
#endif
                    unsigned int atomFlags = (unsigned int)BALLOT(forceInclude || atomDelta.x*atomDelta.x+atomDelta.y*atomDelta.y+atomDelta.z*atomDelta.z < (PADDED_CUTOFF+blockCenterY.w)*(PADDED_CUTOFF+blockCenterY.w));
                    if (atomFlags == 0u)
                        continue;

                    int atom2 = y*TILE_SIZE+indexInWarp;
                    real4 pos2 = posq[atom2];
                    bool atom2Near = true;
#ifdef USE_PERIODIC
                    if (singlePeriodicCopy) {
                        APPLY_PERIODIC_TO_POS_WITH_CENTER(pos2, blockCenterX)
                        real dx2 = pos2.x - blockCenterX.x;
                        real dy2 = pos2.y - blockCenterX.y;
                        real dz2 = pos2.z - blockCenterX.z;
                        atom2Near = (atom2 < NUM_ATOMS && (forceInclude || dx2*dx2 + dy2*dy2 + dz2*dz2 < rX2));
                        if (!__any_sync(0xffffffff, atom2Near))
                            continue;
                    }
#else
                    {
                        real dx2 = pos2.x - blockCenterX.x;
                        real dy2 = pos2.y - blockCenterX.y;
                        real dz2 = pos2.z - blockCenterX.z;
                        atom2Near = (atom2 < NUM_ATOMS && (forceInclude || dx2*dx2 + dy2*dy2 + dz2*dz2 < rX2));
                        if (!__any_sync(0xffffffff, atom2Near))
                            continue;
                    }
#endif
                    pos2.w = 0.5f * (pos2.x * pos2.x + pos2.y * pos2.y + pos2.z * pos2.z);

                    int interacts = 0;
                    if (atom2 < NUM_ATOMS && atom2Near) {
#ifdef USE_PERIODIC
                        if (!singlePeriodicCopy) {
                            unsigned int af = atomFlags;
                            while (af != 0u) {
                                int j = __ffs(af) - 1;
                                af &= af - 1u;
                                real3 delta = trimTo3(pos2)-trimTo3(posBuffer[warpStart+j]);
                                APPLY_PERIODIC_TO_DELTA(delta)
                                interacts |= (delta.x*delta.x+delta.y*delta.y+delta.z*delta.z < PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                            }
                        }
                        else {
#endif
                            if (atomFlags & 0x000000ffu) {
                                #pragma unroll
                                for (int j = 0; j < 8; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0x0000ff00u) {
                                #pragma unroll
                                for (int j = 8; j < 16; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0x00ff0000u) {
                                #pragma unroll
                                for (int j = 16; j < 24; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
                            if (atomFlags & 0xff000000u) {
                                #pragma unroll
                                for (int j = 24; j < 32; j++) {
                                    real4 posj = posBuffer[warpStart+j];
                                    real halfDist2 = posj.w + pos2.w - posj.x*pos2.x - posj.y*pos2.y - posj.z*pos2.z;
                                    interacts |= (halfDist2 < 0.5f * PADDED_CUTOFF_SQUARED ? 1<<j : 0);
                                }
                            }
#ifdef USE_PERIODIC
                        }
#endif
                    }
                    
                    // Add any interacting atoms to the buffer.
                    
                    int includeAtomFlags = BALLOT(interacts);
                    if (interacts) {
                        int index = neighborsInBuffer+__popc(includeAtomFlags&warpMask);
                        buffer[index] = atom2;
                        flagsBuffer[index] = interacts;
                    }
                    neighborsInBuffer += __popc(includeAtomFlags);
                    if (neighborsInBuffer > BUFFER_SIZE-TILE_SIZE) {
                        // Store the new tiles to memory.
                        
#if MAX_BITS_FOR_PAIRS > 0
                        neighborsInBuffer = saveSinglePairs(x, buffer, flagsBuffer, neighborsInBuffer, maxSinglePairs, &interactionCount[1], singlePairs, sumBuffer+warpStart, pairStartIndex);
#endif
                        unsigned int tilesToStore = neighborsInBuffer/TILE_SIZE;
                        if (tilesToStore > 0) {
                            if (indexInWarp == 0)
                                tileStartIndex = atomicAdd(&interactionCount[0], tilesToStore);
                            unsigned int newTileStartIndex = tileStartIndex;
                            if (newTileStartIndex+tilesToStore <= maxTiles) {
                                if (indexInWarp < tilesToStore)
                                    interactingTiles[newTileStartIndex+indexInWarp] = x;
                                #pragma unroll 8 // (GROUP_SIZE / TILE_SIZE)
                                for (int j = 0; j < tilesToStore; j++)
                                    interactingAtoms[(newTileStartIndex+j)*TILE_SIZE+indexInWarp] = buffer[indexInWarp+j*TILE_SIZE];
                            }
                            if (indexInWarp+TILE_SIZE*tilesToStore < BUFFER_SIZE) {
                                buffer[indexInWarp] = buffer[indexInWarp+TILE_SIZE*tilesToStore];
                                flagsBuffer[indexInWarp] = flagsBuffer[indexInWarp+TILE_SIZE*tilesToStore];
                            }
                            neighborsInBuffer -= TILE_SIZE*tilesToStore;
                        }
                    }
                }
            }
        }
#endif
        
        // If we have a partially filled buffer,  store it to memory.
        
#if MAX_BITS_FOR_PAIRS > 0
        if (neighborsInBuffer > 32)
            neighborsInBuffer = saveSinglePairs(x, buffer, flagsBuffer, neighborsInBuffer, maxSinglePairs, &interactionCount[1], singlePairs, sumBuffer+warpStart, pairStartIndex);
#endif
        if (neighborsInBuffer > 0) {
            unsigned int tilesToStore = (neighborsInBuffer+TILE_SIZE-1)/TILE_SIZE;
            if (indexInWarp == 0)
                tileStartIndex = atomicAdd(&interactionCount[0], tilesToStore);
            unsigned int newTileStartIndex = tileStartIndex;
            if (newTileStartIndex+tilesToStore <= maxTiles) {
                if (indexInWarp < tilesToStore)
                    interactingTiles[newTileStartIndex+indexInWarp] = x;
                #pragma unroll 8 // (GROUP_SIZE / TILE_SIZE)
                for (int j = 0; j < tilesToStore; j++)
                    interactingAtoms[(newTileStartIndex+j)*TILE_SIZE+indexInWarp] = (indexInWarp+j*TILE_SIZE < neighborsInBuffer ? buffer[indexInWarp+j*TILE_SIZE] : NUM_ATOMS);
            }
        }
    }
    
    // Record the positions the neighbor list is based on.
    
    for (int i = threadIdx.x+blockIdx.x*blockDim.x; i < NUM_ATOMS; i += blockDim.x*gridDim.x)
        oldPositions[i] = posq[i];
#ifdef USE_DEVICE_BOX
    if (blockIdx.x == 0 && threadIdx.x == 0)
        lastNLBox[0] = deviceBox[0];
#endif
}
