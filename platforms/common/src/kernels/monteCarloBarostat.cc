/**
 * Scale the particle positions with each axis independent.
 */

KERNEL void scalePositions(float scaleX, float scaleY, float scaleZ, int numMolecules, real4 periodicBoxSize,
        real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, GLOBAL real4* RESTRICT posq,
        GLOBAL const int* RESTRICT moleculeAtoms, GLOBAL const int* RESTRICT moleculeStartIndex, GLOBAL const int* RESTRICT smallMoleculeIndices) {
    for (int idx = GLOBAL_ID; idx < numMolecules; idx += GLOBAL_SIZE) {
        int index = smallMoleculeIndices[idx];
        int first = moleculeStartIndex[index];
        int last = moleculeStartIndex[index+1];
        int numAtoms = last-first;

        // Find the center of each molecule.

        real3 center = make_real3(0, 0, 0);
        for (int atom = first; atom < last; atom++) {
            real4 pos = posq[moleculeAtoms[atom]];
            center.x += pos.x;
            center.y += pos.y;
            center.z += pos.z;
        }
        real invNumAtoms = RECIP((real) numAtoms);
        center.x *= invNumAtoms;
        center.y *= invNumAtoms;
        center.z *= invNumAtoms;

        // Now scale the position of the molecule center.

        real3 delta;
        delta.x = center.x*(scaleX-1);
        delta.y = center.y*(scaleY-1);
        delta.z = center.z*(scaleZ-1);
        for (int atom = first; atom < last; atom++) {
            int atomIdx = moleculeAtoms[atom];
            real4 pos = posq[atomIdx];
            pos.x += delta.x;
            pos.y += delta.y;
            pos.z += delta.z;
            posq[atomIdx] = pos;
        }
    }
}

KERNEL void scaleLargeMolecules(float scaleX, float scaleY, float scaleZ, int numLargeMolecules,
        GLOBAL real4* RESTRICT posq, GLOBAL const int* RESTRICT moleculeAtoms,
        GLOBAL const int* RESTRICT moleculeStartIndex, GLOBAL const int* RESTRICT largeMoleculeIndices) {
#ifdef __CUDACC__
    LOCAL real sumX[8];
    LOCAL real sumY[8];
    LOCAL real sumZ[8];
    const int lane = LOCAL_ID & 31;
    const int warpId = LOCAL_ID >> 5;
#else
    LOCAL real sumX[256];
    LOCAL real sumY[256];
    LOCAL real sumZ[256];
#endif
    for (int m = GROUP_ID; m < numLargeMolecules; m += NUM_GROUPS) {
        int mol = largeMoleculeIndices[m];
        int first = moleculeStartIndex[mol];
        int last = moleculeStartIndex[mol+1];
        int numAtoms = last - first;
        real cx = 0, cy = 0, cz = 0;
        for (int atom = first + LOCAL_ID; atom < last; atom += LOCAL_SIZE) {
            real4 pos = posq[moleculeAtoms[atom]];
            cx += pos.x;
            cy += pos.y;
            cz += pos.z;
        }
#ifdef __CUDACC__
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            cx += __shfl_xor_sync(0xffffffff, cx, offset);
            cy += __shfl_xor_sync(0xffffffff, cy, offset);
            cz += __shfl_xor_sync(0xffffffff, cz, offset);
        }
        if (lane == 0) {
            sumX[warpId] = cx;
            sumY[warpId] = cy;
            sumZ[warpId] = cz;
        }
        SYNC_THREADS;
        if (warpId == 0) {
            int nw = LOCAL_SIZE >> 5;
            real bx = (lane < nw ? sumX[lane] : (real)0);
            real by = (lane < nw ? sumY[lane] : (real)0);
            real bz = (lane < nw ? sumZ[lane] : (real)0);
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                bx += __shfl_xor_sync(0xffffffff, bx, offset);
                by += __shfl_xor_sync(0xffffffff, by, offset);
                bz += __shfl_xor_sync(0xffffffff, bz, offset);
            }
            if (lane == 0) {
                sumX[0] = bx;
                sumY[0] = by;
                sumZ[0] = bz;
            }
        }
        SYNC_THREADS;
#else
        sumX[LOCAL_ID] = cx;
        sumY[LOCAL_ID] = cy;
        sumZ[LOCAL_ID] = cz;
        SYNC_THREADS;
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (LOCAL_ID < offset) {
                sumX[LOCAL_ID] += sumX[LOCAL_ID + offset];
                sumY[LOCAL_ID] += sumY[LOCAL_ID + offset];
                sumZ[LOCAL_ID] += sumZ[LOCAL_ID + offset];
            }
            SYNC_THREADS;
        }
#endif
        real invNumAtoms = RECIP((real) numAtoms);
        real dx = (sumX[0] * invNumAtoms) * (scaleX - 1);
        real dy = (sumY[0] * invNumAtoms) * (scaleY - 1);
        real dz = (sumZ[0] * invNumAtoms) * (scaleZ - 1);
        for (int atom = first + LOCAL_ID; atom < last; atom += LOCAL_SIZE) {
            int atomIdx = moleculeAtoms[atom];
            real4 pos = posq[atomIdx];
            pos.x += dx;
            pos.y += dy;
            pos.z += dz;
            posq[atomIdx] = pos;
        }
        SYNC_THREADS;
    }
}

/**
 * Compute the kinetic energy of molecular centers of mass.  Depending on the value
 * of the COMPONENTS macro, this may compute either 1) the total kinetic energy,
 * 2) three components of kinetic energy corresponding to the three axes, or
 * 3) six components corresponding to all elements of the box tensor.
 */
KERNEL void computeMolecularKineticEnergy(int numMolecules, GLOBAL mixed4* RESTRICT velm, GLOBAL const int* RESTRICT moleculeAtoms,
        GLOBAL const int* RESTRICT moleculeStartIndex,
#if COMPONENTS == 1
        GLOBAL mixed* RESTRICT energyBuffer
#else
        GLOBAL mixed* RESTRICT energyBuffer1, GLOBAL mixed* RESTRICT energyBuffer2, GLOBAL mixed* RESTRICT energyBuffer3
#if COMPONENTS == 6
        , GLOBAL mixed* RESTRICT energyBuffer4, GLOBAL mixed* RESTRICT energyBuffer5, GLOBAL mixed* RESTRICT energyBuffer6
#endif
#endif
    ) {
#if COMPONENTS == 1
    GLOBAL mixed* buffers[] = {energyBuffer};
#elif COMPONENTS == 3
    GLOBAL mixed* buffers[] = {energyBuffer1, energyBuffer2, energyBuffer3};
#else
    GLOBAL mixed* buffers[] = {energyBuffer1, energyBuffer2, energyBuffer3, energyBuffer4, energyBuffer5, energyBuffer6};
#endif
    mixed ke[COMPONENTS];
    for (int i = 0; i < COMPONENTS; i++)
        ke[i] = 0;
    for (int index = GLOBAL_ID; index < numMolecules; index += GLOBAL_SIZE) {
        int first = moleculeStartIndex[index];
        int last = moleculeStartIndex[index+1];
        int numAtoms = last-first;
        mixed3 molVel = make_mixed3(0);
        float molMass = 0;
        for (int atom = first; atom < last; atom++) {
            mixed4 v = velm[moleculeAtoms[atom]];
            float mass = (v.w == 0 ? 0 : 1/v.w);
            molVel += mass*trimTo3(v);
            molMass += mass;
        }
        molVel *= (molMass == 0 ? 0 : RECIP((mixed) molMass));
#if COMPONENTS == 1
        ke[0] += 0.5f*molMass*dot(molVel, molVel);
#else
        ke[0] += 0.5f*molMass*molVel.x*molVel.x;
        ke[1] += 0.5f*molMass*molVel.y*molVel.y;
        ke[2] += 0.5f*molMass*molVel.z*molVel.z;
#if COMPONENTS == 6
        ke[3] += 0.5f*molMass*molVel.x*molVel.y;
        ke[4] += 0.5f*molMass*molVel.x*molVel.z;
        ke[5] += 0.5f*molMass*molVel.y*molVel.z;
#endif
#endif
    }

    // Sum the contributions from all the threads in this block and write the result.

    LOCAL mixed tempBuffer[WORK_GROUP_SIZE];
    for (int j = 0; j < COMPONENTS; j++) {
        tempBuffer[LOCAL_ID] = ke[j];
        for (int i = 1; i < WORK_GROUP_SIZE; i *= 2) {
            SYNC_THREADS;
            if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < WORK_GROUP_SIZE)
                tempBuffer[LOCAL_ID] += tempBuffer[LOCAL_ID+i];
        }
        if (LOCAL_ID == 0)
            buffers[j][GROUP_ID] = tempBuffer[0];
        SYNC_THREADS;
    }
}

#if defined(SUPPORTS_GPU_ASYNC_BAROSTAT) && defined(__CUDACC__)
__device__ inline void writeDeviceBoxFloat(float4* deviceBoxFloat, double4 vx, double4 vy, double4 vz) {
    double det = vx.x * vy.y * vz.z;
    double scale = (det != 0.0 ? 1.0 / det : 0.0);
    deviceBoxFloat[0] = make_float4((float) vx.x, (float) vy.y, (float) vz.z, 0.0f);
    deviceBoxFloat[1] = make_float4(1.0f / (float) vx.x, 1.0f / (float) vy.y, 1.0f / (float) vz.z, 0.0f);
    deviceBoxFloat[2] = make_float4((float) vx.x, (float) vx.y, (float) vx.z, 0.0f);
    deviceBoxFloat[3] = make_float4((float) vy.x, (float) vy.y, (float) vy.z, 0.0f);
    deviceBoxFloat[4] = make_float4((float) vz.x, (float) vz.y, (float) vz.z, 0.0f);
    deviceBoxFloat[5] = make_float4((float) (vy.y * vz.z * scale), 0.0f, 0.0f, 0.0f);
    deviceBoxFloat[6] = make_float4((float) (-vy.x * vz.z * scale), (float) (vx.x * vz.z * scale), 0.0f, 0.0f);
    deviceBoxFloat[7] = make_float4((float) ((vy.x * vz.y - vy.y * vz.x) * scale),
                                    (float) (-vx.x * vz.y * scale),
                                    (float) (vx.x * vy.y * scale), 0.0f);
}

KERNEL void barostatSaveAndPropose(
        int paddedNumAtoms,
        GLOBAL const real4* RESTRICT posq, GLOBAL real4* RESTRICT savedPositions,
        GLOBAL const int* RESTRICT fastForce, GLOBAL int* RESTRICT savedFastForce,
        GLOBAL const float4* RESTRICT pmeForce, GLOBAL float4* RESTRICT savedPmeForce,
        GLOBAL const long long* RESTRICT longForce, GLOBAL long long* RESTRICT savedLongForce,
        GLOBAL const int* RESTRICT longForceDirty,
        GLOBAL const mixed* RESTRICT energySum, int energySumSize,
        GLOBAL const double4* RESTRICT deviceBoxDouble, GLOBAL float4* RESTRICT deviceBoxFloat,
        GLOBAL double* RESTRICT stateD, GLOBAL int* RESTRICT stateI,
        GLOBAL const unsigned int* RESTRICT interactionCount, double u1) {
    int d0 = longForceDirty[0];
    for (int i = GLOBAL_ID; i < paddedNumAtoms; i += GLOBAL_SIZE) {
        savedPositions[i] = posq[i];
        savedPmeForce[i] = pmeForce[i];
        savedFastForce[i] = fastForce[i];
        savedFastForce[i + paddedNumAtoms] = fastForce[i + paddedNumAtoms];
        savedFastForce[i + 2 * paddedNumAtoms] = fastForce[i + 2 * paddedNumAtoms];
        if (d0 != 0) {
            savedLongForce[i] = longForce[i];
            savedLongForce[i + paddedNumAtoms] = longForce[i + paddedNumAtoms];
            savedLongForce[i + 2 * paddedNumAtoms] = longForce[i + 2 * paddedNumAtoms];
        }
    }
    if (GROUP_ID == 0) {
        LOCAL double sSum[256];
        double sum = 0.0;
        for (int i = LOCAL_ID; i < energySumSize; i += LOCAL_SIZE)
            sum += (double) energySum[i];
        sSum[LOCAL_ID] = sum;
        SYNC_THREADS;
        for (int stride = LOCAL_SIZE >> 1; stride > 0; stride >>= 1) {
            if (LOCAL_ID < stride)
                sSum[LOCAL_ID] += sSum[LOCAL_ID + stride];
            SYNC_THREADS;
        }
        if (LOCAL_ID == 0) {
            stateD[1] = sSum[0];
            double4 vx = deviceBoxDouble[0];
            double4 vy = deviceBoxDouble[1];
            double4 vz = deviceBoxDouble[2];
            double oldVol = vx.x * vy.y * vz.z;
            double volumeScale = stateD[0];
            double deltaV = volumeScale * 2.0 * (u1 - 0.5);
            double newVol = oldVol + deltaV;
            double lengthScale = (newVol > 0.0 && oldVol > 0.0 ? cbrt(newVol / oldVol) : 1.0);
            stateD[2] = lengthScale;
            stateD[3] = deltaV;
            stateD[4] = oldVol;
            stateD[5] = newVol;
            stateI[3] = (int) interactionCount[0];
            stateI[4] = (int) interactionCount[1];
            stateI[5] = d0;
            double4 tvx = make_double4(vx.x * lengthScale, vx.y * lengthScale, vx.z * lengthScale, 0.0);
            double4 tvy = make_double4(vy.x * lengthScale, vy.y * lengthScale, vy.z * lengthScale, 0.0);
            double4 tvz = make_double4(vz.x * lengthScale, vz.y * lengthScale, vz.z * lengthScale, 0.0);
            writeDeviceBoxFloat(deviceBoxFloat, tvx, tvy, tvz);
        }
    }
}

KERNEL void scalePositionsDeviceScale(
        GLOBAL const double* RESTRICT stateD, int numMolecules,
        GLOBAL real4* RESTRICT posq, GLOBAL const int* RESTRICT moleculeAtoms,
        GLOBAL const int* RESTRICT moleculeStartIndex, GLOBAL const int* RESTRICT smallMoleculeIndices) {
    real scaleM1 = (real) (stateD[2] - 1.0);
    for (int idx = GLOBAL_ID; idx < numMolecules; idx += GLOBAL_SIZE) {
        int index = smallMoleculeIndices[idx];
        int first = moleculeStartIndex[index];
        int last = moleculeStartIndex[index + 1];
        int numAtoms = last - first;
        real3 center = make_real3(0, 0, 0);
        for (int atom = first; atom < last; atom++) {
            real4 pos = posq[moleculeAtoms[atom]];
            center.x += pos.x;
            center.y += pos.y;
            center.z += pos.z;
        }
        real invNumAtoms = RECIP((real) numAtoms);
        real3 delta;
        delta.x = center.x * invNumAtoms * scaleM1;
        delta.y = center.y * invNumAtoms * scaleM1;
        delta.z = center.z * invNumAtoms * scaleM1;
        for (int atom = first; atom < last; atom++) {
            int atomIdx = moleculeAtoms[atom];
            real4 pos = posq[atomIdx];
            pos.x += delta.x;
            pos.y += delta.y;
            pos.z += delta.z;
            posq[atomIdx] = pos;
        }
    }
}

KERNEL void scaleLargeMoleculesDeviceScale(
        GLOBAL const double* RESTRICT stateD, int numLargeMolecules,
        GLOBAL real4* RESTRICT posq, GLOBAL const int* RESTRICT moleculeAtoms,
        GLOBAL const int* RESTRICT moleculeStartIndex, GLOBAL const int* RESTRICT largeMoleculeIndices) {
    LOCAL real sumX[8];
    LOCAL real sumY[8];
    LOCAL real sumZ[8];
    const int lane = LOCAL_ID & 31;
    const int warpId = LOCAL_ID >> 5;
    real scaleM1 = (real) (stateD[2] - 1.0);
    for (int m = GROUP_ID; m < numLargeMolecules; m += NUM_GROUPS) {
        int mol = largeMoleculeIndices[m];
        int first = moleculeStartIndex[mol];
        int last = moleculeStartIndex[mol + 1];
        int numAtoms = last - first;
        real cx = 0, cy = 0, cz = 0;
        for (int atom = first + LOCAL_ID; atom < last; atom += LOCAL_SIZE) {
            real4 pos = posq[moleculeAtoms[atom]];
            cx += pos.x;
            cy += pos.y;
            cz += pos.z;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            cx += __shfl_xor_sync(0xffffffff, cx, offset);
            cy += __shfl_xor_sync(0xffffffff, cy, offset);
            cz += __shfl_xor_sync(0xffffffff, cz, offset);
        }
        if (lane == 0) {
            sumX[warpId] = cx;
            sumY[warpId] = cy;
            sumZ[warpId] = cz;
        }
        SYNC_THREADS;
        if (warpId == 0) {
            int nw = LOCAL_SIZE >> 5;
            real bx = (lane < nw ? sumX[lane] : (real) 0);
            real by = (lane < nw ? sumY[lane] : (real) 0);
            real bz = (lane < nw ? sumZ[lane] : (real) 0);
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                bx += __shfl_xor_sync(0xffffffff, bx, offset);
                by += __shfl_xor_sync(0xffffffff, by, offset);
                bz += __shfl_xor_sync(0xffffffff, bz, offset);
            }
            if (lane == 0) {
                sumX[0] = bx;
                sumY[0] = by;
                sumZ[0] = bz;
            }
        }
        SYNC_THREADS;
        real invNumAtoms = RECIP((real) numAtoms);
        real dx = (sumX[0] * invNumAtoms) * scaleM1;
        real dy = (sumY[0] * invNumAtoms) * scaleM1;
        real dz = (sumZ[0] * invNumAtoms) * scaleM1;
        for (int atom = first + LOCAL_ID; atom < last; atom += LOCAL_SIZE) {
            int atomIdx = moleculeAtoms[atom];
            real4 pos = posq[atomIdx];
            pos.x += dx;
            pos.y += dy;
            pos.z += dz;
            posq[atomIdx] = pos;
        }
        SYNC_THREADS;
    }
}

KERNEL void barostatDecide(
        GLOBAL const mixed* RESTRICT energySum, int energySumSize,
        GLOBAL double4* RESTRICT deviceBoxDouble, GLOBAL float4* RESTRICT deviceBoxFloat,
        GLOBAL double* RESTRICT stateD, GLOBAL int* RESTRICT stateI,
        GLOBAL const unsigned int* RESTRICT interactionCount, GLOBAL unsigned int* RESTRICT asyncMaxCounts,
        GLOBAL int* RESTRICT longForceDirty,
        double feHostC1, double pressure, double kT, int numMolecules,
        double u2, double minAllowedBox, unsigned int maxTiles, unsigned int maxSinglePairs) {
    LOCAL double sSum[128];
    double sum = 0.0;
    for (int i = LOCAL_ID; i < energySumSize; i += LOCAL_SIZE)
        sum += (double) energySum[i];
    sSum[LOCAL_ID] = sum;
    SYNC_THREADS;
    for (int stride = LOCAL_SIZE >> 1; stride > 0; stride >>= 1) {
        if (LOCAL_ID < stride)
            sSum[LOCAL_ID] += sSum[LOCAL_ID + stride];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0) {
        double e1 = sSum[0];
        double e0 = stateD[1];
        double s = stateD[2];
        double deltaV = stateD[3];
        double oldVol = stateD[4];
        double newVol = stateD[5];
        unsigned int c0t = (unsigned int) stateI[3];
        unsigned int c0p = (unsigned int) stateI[4];
        unsigned int c1t = interactionCount[0];
        unsigned int c1p = interactionCount[1];
        asyncMaxCounts[0] = (c0t > c1t ? c0t : c1t);
        asyncMaxCounts[1] = (c0p > c1p ? c0p : c1p);
        double4 vx = deviceBoxDouble[0];
        double4 vy = deviceBoxDouble[1];
        double4 vz = deviceBoxDouble[2];
        double4 tvx = make_double4(vx.x * s, vx.y * s, vx.z * s, 0.0);
        double4 tvy = make_double4(vy.x * s, vy.y * s, vy.z * s, 0.0);
        double4 tvz = make_double4(vz.x * s, vz.y * s, vz.z * s, 0.0);
        bool invalidTrial = (newVol <= 0.0 || oldVol <= 0.0 || !isfinite(e0) || !isfinite(e1) ||
                             tvx.x < minAllowedBox || tvy.y < minAllowedBox || tvz.z < minAllowedBox ||
                             c0t > maxTiles || c0p > maxSinglePairs || c1t > maxTiles || c1p > maxSinglePairs);
        double hostDeltaE = (oldVol > 0.0 && newVol > 0.0 ? feHostC1 * (1.0 / newVol - 1.0 / oldVol) : 0.0);
        double w = (e1 - e0) + hostDeltaE + pressure * deltaV - ((double) numMolecules) * kT * log(newVol / oldVol);
        bool reject = invalidTrial || (w > 0.0 && u2 > exp(-w / kT));
        int d1 = longForceDirty[0];
        stateI[2] = (reject ? 1 : 0);
        stateI[6] = d1;
        if (reject) {
            writeDeviceBoxFloat(deviceBoxFloat, vx, vy, vz);
            if (d1 != stateI[5])
                longForceDirty[0] = stateI[5];
        }
        else {
            deviceBoxDouble[0] = tvx;
            deviceBoxDouble[1] = tvy;
            deviceBoxDouble[2] = tvz;
            deviceBoxDouble[3] = make_double4(1.0 / tvx.x, 1.0 / tvy.y, 1.0 / tvz.z, 0.0);
            stateI[1] += 1;
        }
        int numAttempted = stateI[0] + 1;
        int numAccepted = stateI[1];
        if (numAttempted >= 10) {
            double volumeScale = stateD[0];
            if (numAccepted < 0.25 * numAttempted) {
                stateD[0] = volumeScale / 1.1;
                numAttempted = 0;
                numAccepted = 0;
            }
            else if (numAccepted > 0.75 * numAttempted) {
                double ns = volumeScale * 1.1;
                double cap = oldVol * 0.3;
                stateD[0] = (ns < cap ? ns : cap);
                numAttempted = 0;
                numAccepted = 0;
            }
        }
        stateI[0] = numAttempted;
        stateI[1] = numAccepted;
    }
}

KERNEL void barostatConditionalRestore(
        int paddedNumAtoms, GLOBAL const int* RESTRICT stateI,
        GLOBAL real4* RESTRICT posq, GLOBAL const real4* RESTRICT savedPositions,
        GLOBAL int* RESTRICT fastForce, GLOBAL const int* RESTRICT savedFastForce,
        GLOBAL float4* RESTRICT pmeForce, GLOBAL const float4* RESTRICT savedPmeForce,
        GLOBAL long long* RESTRICT longForce, GLOBAL const long long* RESTRICT savedLongForce) {
    if (stateI[2] == 0)
        return;
    int d0 = stateI[5];
    int d1 = stateI[6];
    for (int i = GLOBAL_ID; i < paddedNumAtoms; i += GLOBAL_SIZE) {
        posq[i] = savedPositions[i];
        pmeForce[i] = savedPmeForce[i];
        fastForce[i] = savedFastForce[i];
        fastForce[i + paddedNumAtoms] = savedFastForce[i + paddedNumAtoms];
        fastForce[i + 2 * paddedNumAtoms] = savedFastForce[i + 2 * paddedNumAtoms];
        if (d0 != 0) {
            longForce[i] = savedLongForce[i];
            longForce[i + paddedNumAtoms] = savedLongForce[i + paddedNumAtoms];
            longForce[i + 2 * paddedNumAtoms] = savedLongForce[i + 2 * paddedNumAtoms];
        }
        else if (d1 != 0) {
            longForce[i] = 0;
            longForce[i + paddedNumAtoms] = 0;
            longForce[i + 2 * paddedNumAtoms] = 0;
        }
    }
}
#endif
