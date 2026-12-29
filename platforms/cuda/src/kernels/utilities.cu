extern "C" {

/**
 * This is called by the various functions below to clear a buffer.
 */
__device__ void clearSingleBuffer(int* __restrict__ buffer, int size) {
    int index = blockDim.x*blockIdx.x+threadIdx.x;
    int4* buffer4 = (int4*) buffer;
    int sizeDiv4 = size/4;
    while (index < sizeDiv4) {
        buffer4[index] = make_int4(0);
        index += blockDim.x*gridDim.x;
    }
    if (blockDim.x*blockIdx.x+threadIdx.x == 0)
        for (int i = sizeDiv4*4; i < size; i++)
            buffer[i] = 0;
}

/**
 * Fill a buffer with 0.
 */
__global__ void clearBuffer(int* __restrict__ buffer, int size) {
    clearSingleBuffer(buffer, size);
}

/**
 * Fill two buffers with 0.
 */
__global__ void clearTwoBuffers(int* __restrict__ buffer1, int size1, int* __restrict__ buffer2, int size2) {
    clearSingleBuffer(buffer1, size1);
    clearSingleBuffer(buffer2, size2);
}

/**
 * Fill three buffers with 0.
 */
__global__ void clearThreeBuffers(int* __restrict__ buffer1, int size1, int* __restrict__ buffer2, int size2, int* __restrict__ buffer3, int size3) {
    clearSingleBuffer(buffer1, size1);
    clearSingleBuffer(buffer2, size2);
    clearSingleBuffer(buffer3, size3);
}

/**
 * Fill four buffers with 0.
 */
__global__ void clearFourBuffers(int* __restrict__ buffer1, int size1, int* __restrict__ buffer2, int size2, int* __restrict__ buffer3, int size3, int* __restrict__ buffer4, int size4) {
    clearSingleBuffer(buffer1, size1);
    clearSingleBuffer(buffer2, size2);
    clearSingleBuffer(buffer3, size3);
    clearSingleBuffer(buffer4, size4);
}

/**
 * Fill five buffers with 0.
 */
__global__ void clearFiveBuffers(int* __restrict__ buffer1, int size1, int* __restrict__ buffer2, int size2, int* __restrict__ buffer3, int size3, int* __restrict__ buffer4, int size4, int* __restrict__ buffer5, int size5) {
    clearSingleBuffer(buffer1, size1);
    clearSingleBuffer(buffer2, size2);
    clearSingleBuffer(buffer3, size3);
    clearSingleBuffer(buffer4, size4);
    clearSingleBuffer(buffer5, size5);
}

/**
 * Fill six buffers with 0.
 */
__global__ void clearSixBuffers(int* __restrict__ buffer1, int size1, int* __restrict__ buffer2, int size2, int* __restrict__ buffer3, int size3, int* __restrict__ buffer4, int size4, int* __restrict__ buffer5, int size5, int* __restrict__ buffer6, int size6) {
    clearSingleBuffer(buffer1, size1);
    clearSingleBuffer(buffer2, size2);
    clearSingleBuffer(buffer3, size3);
    clearSingleBuffer(buffer4, size4);
    clearSingleBuffer(buffer5, size5);
    clearSingleBuffer(buffer6, size6);
}

/**
 * Set a single integer flag in global memory.
 */
__global__ void setIntValue(int* __restrict__ ptr, int value) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        ptr[0] = value;
}

/**
 * Merge 32-bit fastForce (scale 2^14, << 18) and direct float4 pmeForce into 64-bit force buffer,
 * clearing fastForce and pmeForce as they are merged so subsequent reads see exact total forces.
 */
__global__ void mergeFastForce(long long* __restrict__ force, int* __restrict__ fastForce, float4* __restrict__ pmeForce, int* __restrict__ longForceDirty, int numAtoms, int paddedNumAtoms) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        longForceDirty[0] = 1;
    for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < numAtoms; i += blockDim.x*gridDim.x) {
        int fx = fastForce[i];
        int fy = fastForce[i + paddedNumAtoms];
        int fz = fastForce[i + 2*paddedNumAtoms];
        float4 pf = pmeForce[i];
        if (fx != 0 || pf.x != 0.0f) {
            force[i] += (((long long)fx) << 18) + (pf.x != 0.0f ? (long long)(pf.x * (float)0x100000000) : 0LL);
            fastForce[i] = 0;
        }
        if (fy != 0 || pf.y != 0.0f) {
            force[i + paddedNumAtoms] += (((long long)fy) << 18) + (pf.y != 0.0f ? (long long)(pf.y * (float)0x100000000) : 0LL);
            fastForce[i + paddedNumAtoms] = 0;
        }
        if (fz != 0 || pf.z != 0.0f) {
            force[i + 2*paddedNumAtoms] += (((long long)fz) << 18) + (pf.z != 0.0f ? (long long)(pf.z * (float)0x100000000) : 0LL);
            fastForce[i + 2*paddedNumAtoms] = 0;
        }
        if (pf.x != 0.0f || pf.y != 0.0f || pf.z != 0.0f)
            pmeForce[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__global__ void clearFusedCMState(double4* __restrict__ cmState, double invTotalMass, double activeFlag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cmState[0] = make_double4(0.0, 0.0, 0.0, invTotalMass);
        cmState[1] = make_double4(0.0, 0.0, 0.0, activeFlag);
    }
}

__global__ void calcFusedCMVel(const mixed4* __restrict__ velm, int numAtoms, double4* __restrict__ cmState, double invTotalMass) {
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = blockDim.x*blockIdx.x + threadIdx.x; i < numAtoms; i += blockDim.x*gridDim.x) {
        mixed4 v = velm[i];
        if (v.w != 0.0) {
            double m = 1.0 / (double)v.w;
            cx += (double)v.x * m;
            cy += (double)v.y * m;
            cz += (double)v.z * m;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cx += __shfl_xor_sync(0xffffffff, cx, off);
        cy += __shfl_xor_sync(0xffffffff, cy, off);
        cz += __shfl_xor_sync(0xffffffff, cz, off);
    }
    __shared__ double sx[8], sy[8], sz[8];
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    if (lane == 0) {
        sx[warpId] = cx; sy[warpId] = cy; sz[warpId] = cz;
    }
    __syncthreads();
    if (warpId == 0) {
        int nw = blockDim.x >> 5;
        double bx = (lane < nw ? sx[lane] : 0.0);
        double by = (lane < nw ? sy[lane] : 0.0);
        double bz = (lane < nw ? sz[lane] : 0.0);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bx += __shfl_xor_sync(0xffffffff, bx, off);
            by += __shfl_xor_sync(0xffffffff, by, off);
            bz += __shfl_xor_sync(0xffffffff, bz, off);
        }
        if (lane == 0) {
            atomicAdd(&cmState[0].x, bx * invTotalMass);
            atomicAdd(&cmState[0].y, by * invTotalMass);
            atomicAdd(&cmState[0].z, bz * invTotalMass);
        }
    }
}

/**
 * Sum the energy buffer.
 */
__global__ void reduceEnergy(const mixed* __restrict__ energyBuffer, mixed* __restrict__ result, int bufferSize, int workGroupSize) {
    extern __shared__ mixed tempBuffer[];
    const unsigned int thread = threadIdx.x;
    mixed sum = 0;
    for (unsigned int index = blockDim.x*blockIdx.x+threadIdx.x; index < bufferSize; index += blockDim.x*gridDim.x)
        sum += energyBuffer[index];
    tempBuffer[thread] = sum;
    for (int i = 1; i < workGroupSize; i *= 2) {
        __syncthreads();
        if (thread%(i*2) == 0 && thread+i < workGroupSize)
            tempBuffer[thread] += tempBuffer[thread+i];
    }
    if (thread == 0)
        result[blockIdx.x] = tempBuffer[0];
}

/**
 * Record the atomic charges into the posq array.
 */
__global__ void setCharges(real* __restrict__ charges, real4* __restrict__ posq, int* __restrict__ atomOrder, int numAtoms) {
    for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < numAtoms; i += blockDim.x*gridDim.x)
        posq[i].w = charges[atomOrder[i]];
}

__device__ __forceinline__ unsigned int expandBits3D(unsigned int v) {
    v = (v | (v << 8)) & 0x00F00Fu;
    v = (v | (v << 4)) & 0x0C30C3u;
    v = (v | (v << 2)) & 0x249249u;
    return v;
}

__device__ __forceinline__ unsigned int hilbert3d_8bit(unsigned int x, unsigned int y, unsigned int z) {
    unsigned int coords = expandBits3D(x) | (expandBits3D(y) << 1) | (expandBits3D(z) << 2);
    coords ^= coords >> 3;
    unsigned int rotation = 0;
    unsigned int flipBit = 0;
    unsigned int index = 0;
    #pragma unroll
    for (int b = 21; b >= 0; b -= 3) {
        unsigned int bits = ((coords >> b) & 7u) ^ flipBit;
        bits = ((bits >> rotation) | (bits << (3u - rotation))) & 7u;
        index = (index << 3) | bits;
        flipBit = 1u << rotation;
        unsigned int t = bits & (0u - bits) & 3u;
        rotation += 1u + (t > 0u ? 1u : 0u) + (t > 1u ? 1u : 0u);
        if (rotation >= 3u)
            rotation -= 3u;
    }
    index ^= 0x124924u;
    index ^= index >> 1;
    index ^= index >> 2;
    index ^= index >> 4;
    index ^= index >> 8;
    index ^= index >> 16;
    return index;
}

/**
 * Wrap a single molecule into the primary periodic box (1 thread block).
 */
__global__ void wrapSingleMolecule(
        real4* __restrict__ posq,
#ifdef USE_MIXED_PRECISION
        real4* __restrict__ posqCorrection,
#endif
        int4* __restrict__ posCellOffsets,
        int baseOffset, int numMolAtoms, int contiguousAtoms, const int* __restrict__ groupAtoms,
        double4 periodicBoxVecX, double4 periodicBoxVecY, double4 periodicBoxVecZ, double4 invPeriodicBoxSize,
        const double4* __restrict__ devBoxDouble, int useDevBox) {
    if (useDevBox) {
        periodicBoxVecX = devBoxDouble[0];
        periodicBoxVecY = devBoxDouble[1];
        periodicBoxVecZ = devBoxDouble[2];
        invPeriodicBoxSize = devBoxDouble[3];
    }
    __shared__ double sx[256], sy[256], sz[256];
    __shared__ double sShift[3];
    __shared__ int sCell[3];
    double sumX = 0.0, sumY = 0.0, sumZ = 0.0;
    for (int j = threadIdx.x; j < numMolAtoms; j += blockDim.x) {
        int atom = baseOffset + (contiguousAtoms ? j : groupAtoms[j]);
        real4 p = posq[atom];
        sumX += (double) p.x;
        sumY += (double) p.y;
        sumZ += (double) p.z;
    }
    sx[threadIdx.x] = sumX;
    sy[threadIdx.x] = sumY;
    sz[threadIdx.x] = sumZ;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sx[threadIdx.x] += sx[threadIdx.x + stride];
            sy[threadIdx.x] += sy[threadIdx.x + stride];
            sz[threadIdx.x] += sz[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double invN = 1.0 / (double) numMolAtoms;
        double cx = sx[0] * invN;
        double cy = sy[0] * invN;
        double cz = sz[0] * invN;
        int xcell = 0, ycell = 0, zcell = 0;
        double dx = 0.0, dy = 0.0, dz = 0.0;
        if (isfinite(cx) && isfinite(cy) && isfinite(cz)) {
            zcell = (int) floor(cz * invPeriodicBoxSize.z);
            cx -= zcell * periodicBoxVecZ.x;
            cy -= zcell * periodicBoxVecZ.y;
            cz -= zcell * periodicBoxVecZ.z;
            ycell = (int) floor(cy * invPeriodicBoxSize.y);
            cx -= ycell * periodicBoxVecY.x;
            cy -= ycell * periodicBoxVecY.y;
            xcell = (int) floor(cx * invPeriodicBoxSize.x);
            dx = zcell * periodicBoxVecZ.x + ycell * periodicBoxVecY.x + xcell * periodicBoxVecX.x;
            dy = zcell * periodicBoxVecZ.y + ycell * periodicBoxVecY.y;
            dz = zcell * periodicBoxVecZ.z;
        }
        sShift[0] = dx;
        sShift[1] = dy;
        sShift[2] = dz;
        sCell[0] = xcell;
        sCell[1] = ycell;
        sCell[2] = zcell;
    }
    __syncthreads();
    int xcell = sCell[0], ycell = sCell[1], zcell = sCell[2];
    if (xcell == 0 && ycell == 0 && zcell == 0)
        return;
    double dx = sShift[0], dy = sShift[1], dz = sShift[2];
    for (int j = threadIdx.x; j < numMolAtoms; j += blockDim.x) {
        int atom = baseOffset + (contiguousAtoms ? j : groupAtoms[j]);
        real4 p = posq[atom];
#ifdef USE_MIXED_PRECISION
        real4 corr = posqCorrection[atom];
        double px = (double) p.x + (double) corr.x - dx;
        double py = (double) p.y + (double) corr.y - dy;
        double pz = (double) p.z + (double) corr.z - dz;
        real rx = (real) px, ry = (real) py, rz = (real) pz;
        posq[atom] = make_real4(rx, ry, rz, p.w);
        posqCorrection[atom] = make_real4((real)(px - (double)rx), (real)(py - (double)ry), (real)(pz - (double)rz), (real)0);
#else
        p.x -= (real) dx;
        p.y -= (real) dy;
        p.z -= (real) dz;
        posq[atom] = p;
#endif
        int4 off = posCellOffsets[atom];
        off.x -= xcell;
        off.y -= ycell;
        off.z -= zcell;
        posCellOffsets[atom] = off;
    }
}

/**
 * Compute centers, wrap into periodic box, and assign spatial sort bins for each molecule in a group.
 */
__global__ void computeMoleculeBinsAndWrap(
        real4* __restrict__ posq,
#ifdef USE_MIXED_PRECISION
        real4* __restrict__ posqCorrection,
#endif
        int4* __restrict__ posCellOffsets,
        const int* __restrict__ offsets, int numMolecules, int numMolAtoms, int contiguousAtoms, const int* __restrict__ groupAtoms,
        double4 periodicBoxVecX, double4 periodicBoxVecY, double4 periodicBoxVecZ, double4 invPeriodicBoxSize,
        int useHilbert, double invBinWidth, int xbins, int ybins, uint2* __restrict__ molBins,
        const double4* __restrict__ devBoxDouble, int useDevBox, double maxCutoff) {
    if (useDevBox) {
        periodicBoxVecX = devBoxDouble[0];
        periodicBoxVecY = devBoxDouble[1];
        periodicBoxVecZ = devBoxDouble[2];
        invPeriodicBoxSize = devBoxDouble[3];
        double maxBox = fmax(fmax(periodicBoxVecX.x, periodicBoxVecY.y), periodicBoxVecZ.z);
        double binWidth = (useHilbert ? maxBox / 255.0 : 0.2 * maxCutoff);
        invBinWidth = (binWidth > 0.0 ? 1.0 / binWidth : 1.0);
        xbins = 1 + (int) (periodicBoxVecX.x * invBinWidth);
        ybins = 1 + (int) (periodicBoxVecY.y * invBinWidth);
    }
    const double invN = 1.0 / (double) numMolAtoms;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numMolecules; i += blockDim.x * gridDim.x) {
        int baseOffset = offsets[i];
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (int j = 0; j < numMolAtoms; j++) {
            int atom = baseOffset + (contiguousAtoms ? j : groupAtoms[j]);
            real4 p = posq[atom];
            cx += (double) p.x;
            cy += (double) p.y;
            cz += (double) p.z;
        }
        cx *= invN;
        cy *= invN;
        cz *= invN;
        unsigned int key = 0u;
        if (isfinite(cx) && isfinite(cy) && isfinite(cz)) {
            int zcell = (int) floor(cz * invPeriodicBoxSize.z);
            cx -= zcell * periodicBoxVecZ.x;
            cy -= zcell * periodicBoxVecZ.y;
            cz -= zcell * periodicBoxVecZ.z;
            int ycell = (int) floor(cy * invPeriodicBoxSize.y);
            cx -= ycell * periodicBoxVecY.x;
            cy -= ycell * periodicBoxVecY.y;
            int xcell = (int) floor(cx * invPeriodicBoxSize.x);
            cx -= xcell * periodicBoxVecX.x;
            if (xcell != 0 || ycell != 0 || zcell != 0) {
                double dx = zcell * periodicBoxVecZ.x + ycell * periodicBoxVecY.x + xcell * periodicBoxVecX.x;
                double dy = zcell * periodicBoxVecZ.y + ycell * periodicBoxVecY.y;
                double dz = zcell * periodicBoxVecZ.z;
                for (int j = 0; j < numMolAtoms; j++) {
                    int atom = baseOffset + (contiguousAtoms ? j : groupAtoms[j]);
                    real4 p = posq[atom];
#ifdef USE_MIXED_PRECISION
                    real4 corr = posqCorrection[atom];
                    double px = (double) p.x + (double) corr.x - dx;
                    double py = (double) p.y + (double) corr.y - dy;
                    double pz = (double) p.z + (double) corr.z - dz;
                    real rx = (real) px, ry = (real) py, rz = (real) pz;
                    posq[atom] = make_real4(rx, ry, rz, p.w);
                    posqCorrection[atom] = make_real4((real)(px - (double)rx), (real)(py - (double)ry), (real)(pz - (double)rz), (real)0);
#else
                    p.x -= (real) dx;
                    p.y -= (real) dy;
                    p.z -= (real) dz;
                    posq[atom] = p;
#endif
                    int4 off = posCellOffsets[atom];
                    off.x -= xcell;
                    off.y -= ycell;
                    off.z -= zcell;
                    posCellOffsets[atom] = off;
                }
            }
            int bx = (int) (cx * invBinWidth);
            int by = (int) (cy * invBinWidth);
            int bz = (int) (cz * invBinWidth);
            if (useHilbert) {
                bx = min(255, max(0, bx));
                by = min(255, max(0, by));
                bz = min(255, max(0, bz));
                key = hilbert3d_8bit((unsigned int) bx, (unsigned int) by, (unsigned int) bz);
            }
            else {
                bx = min(xbins - 1, max(0, bx));
                by = min(ybins - 1, max(0, by));
                bz = max(0, bz);
                int yodd = by & 1;
                int zodd = bz & 1;
                key = (unsigned int) (bz * xbins * ybins + (zodd ? ybins - by : by) * xbins + (yodd ? xbins - bx : bx));
            }
        }
        molBins[i] = make_uint2(key, (unsigned int) i);
    }
}

/**
 * Gather reordered atoms of a molecule group into dense scratch arrays.
 */
__global__ void gatherGroupAtoms(
        const real4* __restrict__ posq, real4* __restrict__ scratchPosq,
#ifdef USE_MIXED_PRECISION
        const real4* __restrict__ posqCorrection, real4* __restrict__ scratchPosqCorr,
#endif
        const mixed4* __restrict__ velm, mixed4* __restrict__ scratchVelm,
        const int* __restrict__ atomIndex, int* __restrict__ scratchAtomIndex,
        const int4* __restrict__ posCellOffsets, int4* __restrict__ scratchCellOffsets,
        const uint2* __restrict__ molBins, const int* __restrict__ offsets,
        int numMolecules, int numMolAtoms, int contiguousAtoms, const int* __restrict__ groupAtoms) {
    int total = numMolecules * numMolAtoms;
    for (int tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += blockDim.x * gridDim.x) {
        int molIdx = (numMolAtoms == 1 ? tid : tid / numMolAtoms);
        int atomInMol = (numMolAtoms == 1 ? 0 : tid - molIdx * numMolAtoms);
        int atomOffset = (contiguousAtoms ? atomInMol : groupAtoms[atomInMol]);
        int oldMol = (int) molBins[molIdx].y;
        int oldIdx = offsets[oldMol] + atomOffset;
        scratchPosq[tid] = posq[oldIdx];
#ifdef USE_MIXED_PRECISION
        scratchPosqCorr[tid] = posqCorrection[oldIdx];
#endif
        scratchVelm[tid] = velm[oldIdx];
        scratchAtomIndex[tid] = atomIndex[oldIdx];
        scratchCellOffsets[tid] = posCellOffsets[oldIdx];
    }
}

/**
 * Scatter reordered atoms of a molecule group from dense scratch arrays back to main arrays.
 */
__global__ void scatterGroupAtoms(
        real4* __restrict__ posq, const real4* __restrict__ scratchPosq,
#ifdef USE_MIXED_PRECISION
        real4* __restrict__ posqCorrection, const real4* __restrict__ scratchPosqCorr,
#endif
        mixed4* __restrict__ velm, const mixed4* __restrict__ scratchVelm,
        int* __restrict__ atomIndex, const int* __restrict__ scratchAtomIndex,
        int4* __restrict__ posCellOffsets, const int4* __restrict__ scratchCellOffsets,
        const int* __restrict__ offsets,
        int numMolecules, int numMolAtoms, int contiguousAtoms, const int* __restrict__ groupAtoms) {
    int total = numMolecules * numMolAtoms;
    for (int tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += blockDim.x * gridDim.x) {
        int molIdx = (numMolAtoms == 1 ? tid : tid / numMolAtoms);
        int atomInMol = (numMolAtoms == 1 ? 0 : tid - molIdx * numMolAtoms);
        int atomOffset = (contiguousAtoms ? atomInMol : groupAtoms[atomInMol]);
        int newIdx = offsets[molIdx] + atomOffset;
        posq[newIdx] = scratchPosq[tid];
#ifdef USE_MIXED_PRECISION
        posqCorrection[newIdx] = scratchPosqCorr[tid];
#endif
        velm[newIdx] = scratchVelm[tid];
        atomIndex[newIdx] = scratchAtomIndex[tid];
        posCellOffsets[newIdx] = scratchCellOffsets[tid];
    }
}

/**
 * Unwrap periodic cell offsets on GPU prior to changing periodic box vectors.
 */
__global__ void unwrapPositions(
        real4* __restrict__ posq,
#ifdef USE_MIXED_PRECISION
        real4* __restrict__ posqCorrection,
#endif
        int4* __restrict__ posCellOffsets, int numAtoms,
        double4 oldBoxVecX, double4 oldBoxVecY, double4 oldBoxVecZ) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numAtoms; i += blockDim.x * gridDim.x) {
        int4 off = posCellOffsets[i];
        if (off.x != 0 || off.y != 0 || off.z != 0) {
            double ox = (double) off.x, oy = (double) off.y, oz = (double) off.z;
            double sx = oldBoxVecX.x * ox + oldBoxVecY.x * oy + oldBoxVecZ.x * oz;
            double sy = oldBoxVecX.y * ox + oldBoxVecY.y * oy + oldBoxVecZ.y * oz;
            double sz = oldBoxVecX.z * ox + oldBoxVecY.z * oy + oldBoxVecZ.z * oz;
            real4 p = posq[i];
#ifdef USE_MIXED_PRECISION
            real4 corr = posqCorrection[i];
            double px = (double) p.x + (double) corr.x - sx;
            double py = (double) p.y + (double) corr.y - sy;
            double pz = (double) p.z + (double) corr.z - sz;
            real rx = (real) px, ry = (real) py, rz = (real) pz;
            posq[i] = make_real4(rx, ry, rz, p.w);
            posqCorrection[i] = make_real4((real)(px - (double)rx), (real)(py - (double)ry), (real)(pz - (double)rz), (real)0);
#else
            p.x -= (real) sx;
            p.y -= (real) sy;
            p.z -= (real) sz;
            posq[i] = p;
#endif
            posCellOffsets[i] = make_int4(0, 0, 0, 0);
        }
    }
}
}
