enum {VelScale, NoiseScale, MaxParams};

/**
 * Perform the first part of integration: velocity step.
 */

KERNEL void integrateLangevinMiddlePart1(int numAtoms, int paddedNumAtoms, GLOBAL mixed4* RESTRICT velm, GLOBAL const mm_long* RESTRICT force,
        GLOBAL const mixed2* RESTRICT dt) {
    mixed fscale = dt[0].y/(mixed) 0x100000000;
    for (int index = GLOBAL_ID; index < numAtoms; index += GLOBAL_SIZE) {
        mixed4 velocity = velm[index];
        if (velocity.w != 0.0) {
            velocity.x += fscale*velocity.w*force[index];
            velocity.y += fscale*velocity.w*force[index+paddedNumAtoms];
            velocity.z += fscale*velocity.w*force[index+paddedNumAtoms*2];
            velm[index] = velocity;
        }
    }
}

/**
 * Perform the second part of integration: position half step, then interact with heat bath,
 * then another position half step.
 */

KERNEL void integrateLangevinMiddlePart2(int numAtoms, GLOBAL mixed4* RESTRICT velm, GLOBAL mixed4* RESTRICT posDelta,
        GLOBAL mixed4* RESTRICT oldDelta, GLOBAL const mixed* RESTRICT paramBuffer, GLOBAL const mixed2* RESTRICT dt, GLOBAL const float4* RESTRICT random, unsigned int randomIndex
        ) {
    mixed vscale = paramBuffer[VelScale];
    mixed noisescale = paramBuffer[NoiseScale];
    mixed halfdt = 0.5f*dt[0].y;
    int index = GLOBAL_ID;
    randomIndex += index;
    while (index < numAtoms) {
        mixed4 velocity = velm[index];
        if (velocity.w != 0.0) {
            mixed4 delta = make_mixed4(halfdt*velocity.x, halfdt*velocity.y, halfdt*velocity.z, 0);
            mixed sqrtInvMass = SQRT(velocity.w);
            velocity.x = vscale*velocity.x + noisescale*sqrtInvMass*random[randomIndex].x;
            velocity.y = vscale*velocity.y + noisescale*sqrtInvMass*random[randomIndex].y;
            velocity.z = vscale*velocity.z + noisescale*sqrtInvMass*random[randomIndex].z;
            velm[index] = velocity;
            delta += make_mixed4(halfdt*velocity.x, halfdt*velocity.y, halfdt*velocity.z, 0);
            posDelta[index] = delta;
            oldDelta[index] = delta;
        }
        randomIndex += GLOBAL_SIZE;
        index += GLOBAL_SIZE;
    }
}

/**
 * Perform the third part of integration: apply constraint forces to velocities, then record
 * the constrained positions.
 */

KERNEL void integrateLangevinMiddlePart3(int numAtoms, GLOBAL real4* RESTRICT posq, GLOBAL mixed4* RESTRICT velm,
         GLOBAL mixed4* RESTRICT posDelta, GLOBAL mixed4* RESTRICT oldDelta, GLOBAL const mixed2* RESTRICT dt
#ifdef USE_MIXED_PRECISION
        , GLOBAL real4* RESTRICT posqCorrection
#endif
        ) {
    mixed invDt = 1/dt[0].y;
    for (int index = GLOBAL_ID; index < numAtoms; index += GLOBAL_SIZE) {
        mixed4 velocity = velm[index];
        if (velocity.w != 0.0) {
            mixed4 delta = posDelta[index];
            velocity.x += (delta.x-oldDelta[index].x)*invDt;
            velocity.y += (delta.y-oldDelta[index].y)*invDt;
            velocity.z += (delta.z-oldDelta[index].z)*invDt;
            velm[index] = velocity;
#ifdef USE_MIXED_PRECISION
            real4 pos1 = posq[index];
            real4 pos2 = posqCorrection[index];
            mixed4 pos = make_mixed4(pos1.x+(mixed)pos2.x, pos1.y+(mixed)pos2.y, pos1.z+(mixed)pos2.z, pos1.w);
#else
            real4 pos = posq[index];
#endif
            pos.x += delta.x;
            pos.y += delta.y;
            pos.z += delta.z;
#ifdef USE_MIXED_PRECISION
            posq[index] = make_real4((real) pos.x, (real) pos.y, (real) pos.z, (real) pos.w);
            posqCorrection[index] = make_real4(pos.x-(real) pos.x, pos.y-(real) pos.y, pos.z-(real) pos.z, 0);
#else
            posq[index] = pos;
#endif
        }
    }
}

/**
 * Select the step size to use for the next step.
 */

KERNEL void selectLangevinStepSize(int numAtoms, int paddedNumAtoms, mixed maxStepSize, mixed errorTol, mixed friction, mixed kT, GLOBAL mixed2* RESTRICT dt,
        GLOBAL const mixed4* RESTRICT velm, GLOBAL const mm_long* RESTRICT force, GLOBAL mixed* RESTRICT paramBuffer) {
    // Calculate the error.

    LOCAL mixed error[256];
    LOCAL mixed params[MaxParams];
    mixed err = 0;
    const mixed scale = RECIP((mixed) 0x100000000);
    for (int index = LOCAL_ID; index < numAtoms; index += LOCAL_SIZE) {
        mixed3 f = make_mixed3(scale*force[index], scale*force[index+paddedNumAtoms], scale*force[index+paddedNumAtoms*2]);
        mixed invMass = velm[index].w;
        err += (f.x*f.x + f.y*f.y + f.z*f.z)*invMass*invMass;
    }
    error[LOCAL_ID] = err;
    SYNC_THREADS;

    // Sum the errors from all threads.

    for (unsigned int offset = 1; offset < LOCAL_SIZE; offset *= 2) {
        if (LOCAL_ID+offset < LOCAL_SIZE && (LOCAL_ID&(2*offset-1)) == 0)
            error[LOCAL_ID] += error[LOCAL_ID+offset];
        SYNC_THREADS;
    }
    if (GLOBAL_ID == 0) {
        // Select the new step size.

        mixed totalError = SQRT(error[0]/(numAtoms*3));
        mixed newStepSize = SQRT(errorTol/totalError);
        mixed oldStepSize = dt[0].y;
        if (oldStepSize > 0.0f)
            newStepSize = min(newStepSize, oldStepSize*2.0f); // For safety, limit how quickly dt can increase.
        if (newStepSize > oldStepSize && newStepSize < 1.1f*oldStepSize)
            newStepSize = oldStepSize; // Keeping dt constant between steps improves the behavior of the integrator.
        if (newStepSize > maxStepSize)
            newStepSize = maxStepSize;
        dt[0].y = newStepSize;

        // Recalculate the integration parameters.

        mixed vscale = exp(-newStepSize*friction);
        mixed noisescale = sqrt(kT*(1-vscale*vscale));
        params[VelScale] = vscale;
        params[NoiseScale] = noisescale;
    }
    SYNC_THREADS;
    if (LOCAL_ID < MaxParams)
        paramBuffer[LOCAL_ID] = params[LOCAL_ID];
}

#if defined(__CUDACC__) && (defined(USE_MIXED_PRECISION) || defined(USE_DOUBLE_PRECISION))
inline DEVICE mixed fastRcpLM(mixed x) {
    mixed y = (mixed) __frcp_rn((float) x);
    return y * fma(-x, y, 2.0);
}
inline DEVICE mixed fastRsqrtLM(mixed x) {
    mixed y = (mixed) rsqrtf((float) x);
    return y * fma(-0.5 * x * y, y, 1.5);
}
inline DEVICE mixed fastSqrtLM(mixed x) {
    return (x > 1e-30) ? (x * fastRsqrtLM(x)) : SQRT(x);
}
#else
inline DEVICE mixed fastRcpLM(mixed x) { return RECIP(x); }
inline DEVICE mixed fastRsqrtLM(mixed x) { return RSQRT(x); }
inline DEVICE mixed fastSqrtLM(mixed x) { return SQRT(x); }
#endif

#if !defined(USE_DOUBLE_PRECISION) && defined(__CUDACC__)
typedef float c_real;
typedef float3 c_real3;
#define make_c_real3 make_float3
inline DEVICE float c_rcp(float x) { return __frcp_rn(x); }
inline DEVICE float c_rsqrt(float x) { return rsqrtf(x); }
inline DEVICE float c_sqrt(float x) { return sqrtf(x); }
inline DEVICE float c_fabs(float x) { return fabsf(x); }
#else
typedef mixed c_real;
typedef mixed3 c_real3;
#define make_c_real3 make_mixed3
inline DEVICE mixed c_rcp(mixed x) { return fastRcpLM(x); }
inline DEVICE mixed c_rsqrt(mixed x) { return fastRsqrtLM(x); }
inline DEVICE mixed c_sqrt(mixed x) { return fastSqrtLM(x); }
inline DEVICE mixed c_fabs(mixed x) { return fabs(x); }
#endif

inline DEVICE mixed3 loadPosLM(GLOBAL const real4* RESTRICT posq,
#ifdef USE_MIXED_PRECISION
        GLOBAL const real4* RESTRICT posqCorrection,
#endif
        int index, real& outQ) {
    real4 p1 = posq[index];
    outQ = p1.w;
#ifdef USE_MIXED_PRECISION
    real4 p2 = posqCorrection[index];
    return make_mixed3((mixed)p1.x + (mixed)p2.x, (mixed)p1.y + (mixed)p2.y, (mixed)p1.z + (mixed)p2.z);
#else
    return make_mixed3(p1.x, p1.y, p1.z);
#endif
}

inline DEVICE void storePosLM(GLOBAL real4* RESTRICT posq,
#ifdef USE_MIXED_PRECISION
        GLOBAL real4* RESTRICT posqCorrection,
#endif
        int index, mixed px, mixed py, mixed pz, real q) {
#ifdef USE_MIXED_PRECISION
    real rx = (real) px;
    real ry = (real) py;
    real rz = (real) pz;
    posq[index] = make_real4(rx, ry, rz, q);
    posqCorrection[index] = make_real4((real)(px - (mixed)rx), (real)(py - (mixed)ry), (real)(pz - (mixed)rz), (real)0);
#else
    posq[index] = make_real4((real)px, (real)py, (real)pz, q);
#endif
}

inline DEVICE void philox4x32_7(unsigned int& c0, unsigned int& c1, unsigned int& c2, unsigned int& c3, unsigned int seed) {
    unsigned int k0 = seed;
    unsigned int k1 = seed ^ 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 7; r++) {
#ifdef __CUDACC__
        unsigned int hi0 = __umulhi(0xD2511F53u, c0);
        unsigned int lo0 = 0xD2511F53u * c0;
        unsigned int hi1 = __umulhi(0xCD9E8D57u, c2);
        unsigned int lo1 = 0xCD9E8D57u * c2;
#else
        mm_ulong p0 = (mm_ulong)0xD2511F53u * (mm_ulong)c0;
        mm_ulong p1 = (mm_ulong)0xCD9E8D57u * (mm_ulong)c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32), lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32), lo1 = (unsigned int)p1;
#endif
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

inline DEVICE float4 philoxGaussian4(unsigned int id, unsigned int subId, mm_ulong stepCounter, unsigned int seed) {
    unsigned int c0 = id, c1 = (unsigned int)(stepCounter & 0xffffffffu), c2 = (unsigned int)(stepCounter >> 32), c3 = subId ^ 0x517cc1b7u;
    philox4x32_7(c0, c1, c2, c3, seed);
    const float inv2p32 = 2.3283064365386963e-10f;
    float u1 = ((float)c0 + 0.5f) * inv2p32;
    float u2 = ((float)c1) * (6.283185307179586f * inv2p32);
    float u3 = ((float)c2 + 0.5f) * inv2p32;
    float u4 = ((float)c3) * (6.283185307179586f * inv2p32);
#ifdef __CUDACC__
    float r1 = sqrtf(-2.0f * __logf(u1));
    float r2 = sqrtf(-2.0f * __logf(u3));
    float s1, cs1, s2, cs2;
    __sincosf(u2, &s1, &cs1);
    __sincosf(u4, &s2, &cs2);
    return make_float4(r1 * cs1, r1 * s1, r2 * cs2, r2 * s2);
#else
    float r1 = SQRT(-2.0f * LOG(u1));
    float r2 = SQRT(-2.0f * LOG(u3));
    return make_float4(r1 * COS(u2), r1 * SIN(u2), r2 * COS(u4), r2 * SIN(u4));
#endif
}

inline DEVICE float3 philoxGaussian3(unsigned int atomIdx, mm_ulong stepCounter, unsigned int seed) {
    unsigned int c0 = atomIdx, c1 = (unsigned int)(stepCounter & 0xffffffffu), c2 = (unsigned int)(stepCounter >> 32), c3 = 0x517cc1b7u;
    philox4x32_7(c0, c1, c2, c3, seed);
    const float inv2p32 = 2.3283064365386963e-10f;
    float u1 = ((float)c0 + 0.5f) * inv2p32;
    float u2 = ((float)c1) * (6.283185307179586f * inv2p32);
    float u3 = ((float)c2 + 0.5f) * inv2p32;
    float u4 = ((float)c3) * (6.283185307179586f * inv2p32);
#ifdef __CUDACC__
    float r1 = sqrtf(-2.0f * __logf(u1));
    float r2 = sqrtf(-2.0f * __logf(u3));
    float s1, cs1;
    __sincosf(u2, &s1, &cs1);
    return make_float3(r1 * cs1, r1 * s1, r2 * __cosf(u4));
#else
    float r1 = SQRT(-2.0f * LOG(u1));
    float r2 = SQRT(-2.0f * LOG(u3));
    return make_float3(r1 * COS(u2), r1 * SIN(u2), r2 * COS(u4));
#endif
}

inline DEVICE float philoxGaussian1(unsigned int id, unsigned int subId, mm_ulong stepCounter, unsigned int seed) {
    unsigned int c0 = id, c1 = (unsigned int)(stepCounter & 0xffffffffu), c2 = (unsigned int)(stepCounter >> 32), c3 = subId ^ 0x517cc1b7u;
    philox4x32_7(c0, c1, c2, c3, seed);
    const float inv2p32 = 2.3283064365386963e-10f;
    float u1 = ((float)c0 + 0.5f) * inv2p32;
    float u2 = ((float)c1) * (6.283185307179586f * inv2p32);
#ifdef __CUDACC__
    return sqrtf(-2.0f * __logf(u1)) * __cosf(u2);
#else
    return SQRT(-2.0f * LOG(u1)) * COS(u2);
#endif
}

inline DEVICE void philoxGaussian9(unsigned int id, mm_ulong stepCounter, unsigned int seed,
        float& g0, float& g1, float& g2, float& g3, float& g4, float& g5, float& g6, float& g7, float& g8) {
    unsigned int r0 = id, r1 = (unsigned int)(stepCounter & 0xffffffffu), r2 = (unsigned int)(stepCounter >> 32), r3 = 0x517cc1b7u;
    philox4x32_7(r0, r1, r2, r3, seed);
    unsigned int s0 = id, s1 = (unsigned int)(stepCounter & 0xffffffffu), s2 = (unsigned int)(stepCounter >> 32), s3 = 0x517cc1b6u;
    philox4x32_7(s0, s1, s2, s3, seed);
    unsigned int u0 = r0 & 0xffffffu;
    unsigned int u1 = r1 & 0xffffffu;
    unsigned int u2 = r2 & 0xffffffu;
    unsigned int u3 = r3 & 0xffffffu;
    unsigned int u4 = (r0 >> 24) | ((r1 >> 16) & 0xff00u) | ((r2 >> 8) & 0xff0000u);
    unsigned int u5 = s0 & 0xffffffu;
    unsigned int u6 = s1 & 0xffffffu;
    unsigned int u7 = s2 & 0xffffffu;
    unsigned int u8 = s3 & 0xffffffu;
    unsigned int u9 = (s0 >> 24) | ((s1 >> 16) & 0xff00u) | ((s2 >> 8) & 0xff0000u);
    const float inv2p24 = 5.9604644775390625e-8f;
    const float twoPiInv2p24 = 6.283185307179586f * inv2p24;
#ifdef __CUDACC__
    const float neg2ln2 = -1.3862943611198906f;
    float a0 = sqrtf(neg2ln2 * __log2f(((float)u0 + 0.5f) * inv2p24));
    float a1 = sqrtf(neg2ln2 * __log2f(((float)u2 + 0.5f) * inv2p24));
    float a2 = sqrtf(neg2ln2 * __log2f(((float)u4 + 0.5f) * inv2p24));
    float a3 = sqrtf(neg2ln2 * __log2f(((float)u6 + 0.5f) * inv2p24));
    float a4 = sqrtf(neg2ln2 * __log2f(((float)u8 + 0.5f) * inv2p24));
    float sn, cs;
    __sincosf((float)u1 * twoPiInv2p24, &sn, &cs); g0 = a0 * cs; g1 = a0 * sn;
    __sincosf((float)u3 * twoPiInv2p24, &sn, &cs); g2 = a1 * cs; g3 = a1 * sn;
    __sincosf((float)u5 * twoPiInv2p24, &sn, &cs); g4 = a2 * cs; g5 = a2 * sn;
    __sincosf((float)u7 * twoPiInv2p24, &sn, &cs); g6 = a3 * cs; g7 = a3 * sn;
    g8 = a4 * __cosf((float)u9 * twoPiInv2p24);
#else
    float a0 = SQRT(-2.0f * LOG(((float)u0 + 0.5f) * inv2p24));
    float a1 = SQRT(-2.0f * LOG(((float)u2 + 0.5f) * inv2p24));
    float a2 = SQRT(-2.0f * LOG(((float)u4 + 0.5f) * inv2p24));
    float a3 = SQRT(-2.0f * LOG(((float)u6 + 0.5f) * inv2p24));
    float a4 = SQRT(-2.0f * LOG(((float)u8 + 0.5f) * inv2p24));
    float t1 = (float)u1 * twoPiInv2p24, t3 = (float)u3 * twoPiInv2p24, t5 = (float)u5 * twoPiInv2p24, t7 = (float)u7 * twoPiInv2p24, t9 = (float)u9 * twoPiInv2p24;
    g0 = a0 * COS(t1); g1 = a0 * SIN(t1);
    g2 = a1 * COS(t3); g3 = a1 * SIN(t3);
    g4 = a2 * COS(t5); g5 = a2 * SIN(t5);
    g6 = a3 * COS(t7); g7 = a3 * SIN(t7);
    g8 = a4 * COS(t9);
#endif
}

/**
 * Advance device-side RNG step counter (for CUDA Graph compatibility).
 */
KERNEL void advanceRngStep(GLOBAL mm_ulong* RESTRICT rngStepBuf
#ifdef USE_FAST_FORCE
        , GLOBAL double4* RESTRICT cmState
#endif
        ) {
    if (GLOBAL_ID == 0) {
        rngStepBuf[0]++;
#ifdef USE_FAST_FORCE
        double4 accum = cmState[1];
        if (accum.w != 0.0) {
            double invM = cmState[0].w;
            cmState[0] = make_double4(accum.x * invM, accum.y * invM, accum.z * invM, invM);
            cmState[1] = make_double4(0.0, 0.0, 0.0, 1.0);
        }
#endif
    }
}

#ifndef HAS_SETTLE
#define HAS_SETTLE 1
#endif
#ifndef HAS_SHAKE
#define HAS_SHAKE 1
#endif
#ifndef HAS_UNCONSTRAINED
#define HAS_UNCONSTRAINED 1
#endif
#ifndef LM_BLOCK_SIZE
#define LM_BLOCK_SIZE 128
#endif

#ifdef USE_FAST_FORCE
inline DEVICE c_real3 loadAndZeroForceLM(int a, int paddedNumAtoms,
        GLOBAL mm_long* RESTRICT force,
        GLOBAL int* RESTRICT fastForce,
        GLOBAL const float4* RESTRICT pmeForce,
        bool readLongForce, bool clearInPlace, bool zeroLongForce,
        c_real fscale, c_real dt, c_real invM) {
    int ffx = fastForce[a];
    int ffy = fastForce[a + paddedNumAtoms];
    int ffz = fastForce[a + paddedNumAtoms*2];
    if (clearInPlace) {
        fastForce[a] = 0;
        fastForce[a + paddedNumAtoms] = 0;
        fastForce[a + paddedNumAtoms*2] = 0;
    }
    c_real fs = fscale * invM;
    c_real dtM = dt * invM;
    float4 pf = pmeForce[a];
    c_real lx = (c_real)0, ly = (c_real)0, lz = (c_real)0;
    if (readLongForce) {
        mm_long fx = force[a];
        mm_long fy = force[a + paddedNumAtoms];
        mm_long fz = force[a + paddedNumAtoms*2];
        lx = (c_real)fx; ly = (c_real)fy; lz = (c_real)fz;
        if (zeroLongForce) {
            if (fx != 0) force[a] = 0;
            if (fy != 0) force[a + paddedNumAtoms] = 0;
            if (fz != 0) force[a + paddedNumAtoms*2] = 0;
        }
    }
    return make_c_real3(
        fs * (lx + (c_real)ffx * (c_real)262144.0f) + dtM * (c_real)pf.x,
        fs * (ly + (c_real)ffy * (c_real)262144.0f) + dtM * (c_real)pf.y,
        fs * (lz + (c_real)ffz * (c_real)262144.0f) + dtM * (c_real)pf.z);
}
#endif

/**
 * Fused LangevinMiddle step (Part1 + Velocity Constraints + Part2 + Position Constraints + Part3)
 * for all SHAKE clusters, SETTLE clusters, and unconstrained atoms in a single kernel launch.
 */
#ifdef __CUDACC__
KERNEL __launch_bounds__(LM_BLOCK_SIZE) void integrateLangevinMiddleFused(
#else
KERNEL void integrateLangevinMiddleFused(
#endif
        int numSettle, int numShake, int numUnconstrained, int paddedNumAtoms,
        GLOBAL real4* RESTRICT posq,
#ifdef USE_MIXED_PRECISION
        GLOBAL real4* RESTRICT posqCorrection,
#endif
        GLOBAL mixed4* RESTRICT velm,
        GLOBAL mm_long* RESTRICT force,
#ifdef USE_FAST_FORCE
        GLOBAL int* RESTRICT fastForce,
        GLOBAL const float4* RESTRICT pmeForce,
        GLOBAL int* RESTRICT longForceDirty,
        int clearInPlaceFlag,
#endif
        GLOBAL const mixed* RESTRICT paramBuffer,
        GLOBAL const int4* RESTRICT settleAtoms,
        GLOBAL const mixed4* RESTRICT settlePrecomp,
        GLOBAL const int4* RESTRICT shakeAtoms,
        GLOBAL const float4* RESTRICT shakeParams,
        GLOBAL const int* RESTRICT unconstrainedAtoms,
        unsigned int rngSeed,
        GLOBAL mm_ulong* RESTRICT rngStepBuf
#ifdef USE_FAST_FORCE
        , GLOBAL double4* RESTRICT cmState
        , GLOBAL int* RESTRICT doneBlocks
#endif
        ) {
    const c_real vscale = (c_real) paramBuffer[0];
    const c_real noisescale = (c_real) paramBuffer[1];
    const c_real dt = (c_real) paramBuffer[2];
    const c_real halfdt = (c_real)0.5 * dt;
    const c_real invDt = (c_real) paramBuffer[3];
    const c_real tol = (c_real) paramBuffer[4];
    const c_real fscale = (c_real) paramBuffer[5];
    const mm_ulong rngStep = rngStepBuf[0];
#ifdef USE_FAST_FORCE
    const bool clearInPlace = (clearInPlaceFlag != 0);
    const bool readLongForce = (!clearInPlace) || (longForceDirty[0] != 0);
    const bool zeroLongForce = clearInPlace && readLongForce;
    const double4 cmVel4 = cmState[0];
    const c_real cmVx = (c_real)cmVel4.x, cmVy = (c_real)cmVel4.y, cmVz = (c_real)cmVel4.z;
    const bool doAccumCM = (cmState[1].w != 0.0);
    c_real accumCMx = (c_real)0.0, accumCMy = (c_real)0.0, accumCMz = (c_real)0.0;
#endif
    const int shakeEnd = (numShake + 31) & ~31;
    const int settleEnd = shakeEnd + ((numSettle + 31) & ~31);
    const int totalWork = settleEnd + numUnconstrained;

    for (int tid = GLOBAL_ID; tid < totalWork; tid += GLOBAL_SIZE) {
        if (tid < shakeEnd) {
#if HAS_SHAKE
            int si = tid;
            if (si >= numShake)
                continue;
            int4 atoms = shakeAtoms[si];
            float4 params = shakeParams[si];
            c_real invMassCentral = (c_real)params.x;
            c_real avgMass = (c_real)params.y;
            c_real d2 = (c_real)params.z;
            c_real invMassPeripheral = (c_real)params.w;
            real q0, q1, q2 = 0, q3 = 0;
#ifdef USE_MIXED_PRECISION
            mixed3 pos0 = loadPosLM(posq, posqCorrection, atoms.x, q0);
            mixed3 pos1 = loadPosLM(posq, posqCorrection, atoms.y, q1);
#else
            mixed3 pos0 = loadPosLM(posq, atoms.x, q0);
            mixed3 pos1 = loadPosLM(posq, atoms.y, q1);
#endif
            c_real3 rij1 = make_c_real3((c_real)(pos0.x-pos1.x), (c_real)(pos0.y-pos1.y), (c_real)(pos0.z-pos1.z));
            c_real rij1sq = rij1.x*rij1.x + rij1.y*rij1.y + rij1.z*rij1.z;
            mixed3 pos2 = make_mixed3(0, 0, 0), pos3 = make_mixed3(0, 0, 0);
            c_real3 rij2 = make_c_real3(0, 0, 0), rij3 = make_c_real3(0, 0, 0);
            c_real rij2sq = 0, rij3sq = 0;
            mixed4 v0m = velm[atoms.x];
            mixed4 v1m = velm[atoms.y];
#ifdef USE_FAST_FORCE
            v0m.x -= cmVx; v0m.y -= cmVy; v0m.z -= cmVz;
            v1m.x -= cmVx; v1m.y -= cmVy; v1m.z -= cmVz;
#endif
            mixed4 v2m = make_mixed4(0), v3m = make_mixed4(0);
            c_real invM0 = (c_real)v0m.w, invM1 = (c_real)v1m.w, invM2 = (c_real)0, invM3 = (c_real)0;
            c_real3 cv0 = make_c_real3((c_real)v0m.x, (c_real)v0m.y, (c_real)v0m.z);
            c_real3 cv1 = make_c_real3((c_real)v1m.x, (c_real)v1m.y, (c_real)v1m.z);
            c_real3 cv2 = make_c_real3(0, 0, 0), cv3 = make_c_real3(0, 0, 0);
            if (invM0 != (c_real)0.0) {
#ifdef USE_FAST_FORCE
                c_real3 dv = loadAndZeroForceLM(atoms.x, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM0);
                cv0.x += dv.x; cv0.y += dv.y; cv0.z += dv.z;
#else
                c_real fs = fscale * invM0;
                cv0.x += fs * (c_real)force[atoms.x];
                cv0.y += fs * (c_real)force[atoms.x + paddedNumAtoms];
                cv0.z += fs * (c_real)force[atoms.x + paddedNumAtoms*2];
#endif
            }
            if (invM1 != (c_real)0.0) {
#ifdef USE_FAST_FORCE
                c_real3 dv = loadAndZeroForceLM(atoms.y, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM1);
                cv1.x += dv.x; cv1.y += dv.y; cv1.z += dv.z;
#else
                c_real fs = fscale * invM1;
                cv1.x += fs * (c_real)force[atoms.y];
                cv1.y += fs * (c_real)force[atoms.y + paddedNumAtoms];
                cv1.z += fs * (c_real)force[atoms.y + paddedNumAtoms*2];
#endif
            }
            if (atoms.z != -1) {
#ifdef USE_MIXED_PRECISION
                pos2 = loadPosLM(posq, posqCorrection, atoms.z, q2);
#else
                pos2 = loadPosLM(posq, atoms.z, q2);
#endif
                rij2 = make_c_real3((c_real)(pos0.x-pos2.x), (c_real)(pos0.y-pos2.y), (c_real)(pos0.z-pos2.z));
                rij2sq = rij2.x*rij2.x + rij2.y*rij2.y + rij2.z*rij2.z;
                v2m = velm[atoms.z];
#ifdef USE_FAST_FORCE
                v2m.x -= cmVx; v2m.y -= cmVy; v2m.z -= cmVz;
#endif
                invM2 = (c_real)v2m.w;
                cv2 = make_c_real3((c_real)v2m.x, (c_real)v2m.y, (c_real)v2m.z);
                if (invM2 != (c_real)0.0) {
#ifdef USE_FAST_FORCE
                    c_real3 dv = loadAndZeroForceLM(atoms.z, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM2);
                    cv2.x += dv.x; cv2.y += dv.y; cv2.z += dv.z;
#else
                    c_real fs = fscale * invM2;
                    cv2.x += fs * (c_real)force[atoms.z];
                    cv2.y += fs * (c_real)force[atoms.z + paddedNumAtoms];
                    cv2.z += fs * (c_real)force[atoms.z + paddedNumAtoms*2];
#endif
                }
            }
            if (atoms.w != -1) {
#ifdef USE_MIXED_PRECISION
                pos3 = loadPosLM(posq, posqCorrection, atoms.w, q3);
#else
                pos3 = loadPosLM(posq, atoms.w, q3);
#endif
                rij3 = make_c_real3((c_real)(pos0.x-pos3.x), (c_real)(pos0.y-pos3.y), (c_real)(pos0.z-pos3.z));
                rij3sq = rij3.x*rij3.x + rij3.y*rij3.y + rij3.z*rij3.z;
                v3m = velm[atoms.w];
#ifdef USE_FAST_FORCE
                v3m.x -= cmVx; v3m.y -= cmVy; v3m.z -= cmVz;
#endif
                invM3 = (c_real)v3m.w;
                cv3 = make_c_real3((c_real)v3m.x, (c_real)v3m.y, (c_real)v3m.z);
                if (invM3 != (c_real)0.0) {
#ifdef USE_FAST_FORCE
                    c_real3 dv = loadAndZeroForceLM(atoms.w, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM3);
                    cv3.x += dv.x; cv3.y += dv.y; cv3.z += dv.z;
#else
                    c_real fs = fscale * invM3;
                    cv3.x += fs * (c_real)force[atoms.w];
                    cv3.y += fs * (c_real)force[atoms.w + paddedNumAtoms];
                    cv3.z += fs * (c_real)force[atoms.w + paddedNumAtoms*2];
#endif
                }
            }

            // Velocity SHAKE (in c_real).
            c_real fac1 = -(c_real)2.0 * avgMass * c_rcp(rij1sq);
            c_real fac2 = (atoms.z != -1) ? (-(c_real)2.0 * avgMass * c_rcp(rij2sq)) : (c_real)0;
            c_real fac3 = (atoms.w != -1) ? (-(c_real)2.0 * avgMass * c_rcp(rij3sq)) : (c_real)0;
            bool converged = false;
            int iteration = 0;
            while (iteration < 15 && !converged) {
                converged = true;
                c_real rrpr = (cv0.x-cv1.x)*rij1.x + (cv0.y-cv1.y)*rij1.y + (cv0.z-cv1.z)*rij1.z;
                c_real delta = fac1*rrpr;
                c_real3 dr = rij1*delta;
                cv0.x += dr.x*invMassCentral; cv0.y += dr.y*invMassCentral; cv0.z += dr.z*invMassCentral;
                cv1.x -= dr.x*invMassPeripheral; cv1.y -= dr.y*invMassPeripheral; cv1.z -= dr.z*invMassPeripheral;
                if (c_fabs(delta) > tol) converged = false;
                if (atoms.z != -1) {
                    rrpr = (cv0.x-cv2.x)*rij2.x + (cv0.y-cv2.y)*rij2.y + (cv0.z-cv2.z)*rij2.z;
                    delta = fac2*rrpr;
                    dr = rij2*delta;
                    cv0.x += dr.x*invMassCentral; cv0.y += dr.y*invMassCentral; cv0.z += dr.z*invMassCentral;
                    cv2.x -= dr.x*invMassPeripheral; cv2.y -= dr.y*invMassPeripheral; cv2.z -= dr.z*invMassPeripheral;
                    if (c_fabs(delta) > tol) converged = false;
                }
                if (atoms.w != -1) {
                    rrpr = (cv0.x-cv3.x)*rij3.x + (cv0.y-cv3.y)*rij3.y + (cv0.z-cv3.z)*rij3.z;
                    delta = fac3*rrpr;
                    dr = rij3*delta;
                    cv0.x += dr.x*invMassCentral; cv0.y += dr.y*invMassCentral; cv0.z += dr.z*invMassCentral;
                    cv3.x -= dr.x*invMassPeripheral; cv3.y -= dr.y*invMassPeripheral; cv3.z -= dr.z*invMassPeripheral;
                    if (c_fabs(delta) > tol) converged = false;
                }
                iteration++;
            }

            // Part 2: half step + OU thermostat + half step (in c_real).
            c_real3 old0 = make_c_real3(0, 0, 0), old1 = make_c_real3(0, 0, 0);
            c_real3 old2 = make_c_real3(0, 0, 0), old3 = make_c_real3(0, 0, 0);
            if (invM0 != (c_real)0.0) {
                old0 = make_c_real3(halfdt*cv0.x, halfdt*cv0.y, halfdt*cv0.z);
                if (noisescale != (c_real)0.0) {
                    float3 r = philoxGaussian3((unsigned int)atoms.x, rngStep, rngSeed);
                    c_real ns = noisescale * c_sqrt(invM0);
                    cv0.x = vscale*cv0.x + ns*(c_real)r.x; cv0.y = vscale*cv0.y + ns*(c_real)r.y; cv0.z = vscale*cv0.z + ns*(c_real)r.z;
                } else { cv0.x *= vscale; cv0.y *= vscale; cv0.z *= vscale; }
                old0.x += halfdt*cv0.x; old0.y += halfdt*cv0.y; old0.z += halfdt*cv0.z;
            }
            if (invM1 != (c_real)0.0) {
                old1 = make_c_real3(halfdt*cv1.x, halfdt*cv1.y, halfdt*cv1.z);
                if (noisescale != (c_real)0.0) {
                    float3 r = philoxGaussian3((unsigned int)atoms.y, rngStep, rngSeed);
                    c_real ns = noisescale * c_sqrt(invM1);
                    cv1.x = vscale*cv1.x + ns*(c_real)r.x; cv1.y = vscale*cv1.y + ns*(c_real)r.y; cv1.z = vscale*cv1.z + ns*(c_real)r.z;
                } else { cv1.x *= vscale; cv1.y *= vscale; cv1.z *= vscale; }
                old1.x += halfdt*cv1.x; old1.y += halfdt*cv1.y; old1.z += halfdt*cv1.z;
            }
            if (atoms.z != -1 && invM2 != (c_real)0.0) {
                old2 = make_c_real3(halfdt*cv2.x, halfdt*cv2.y, halfdt*cv2.z);
                if (noisescale != (c_real)0.0) {
                    float3 r = philoxGaussian3((unsigned int)atoms.z, rngStep, rngSeed);
                    c_real ns = noisescale * c_sqrt(invM2);
                    cv2.x = vscale*cv2.x + ns*(c_real)r.x; cv2.y = vscale*cv2.y + ns*(c_real)r.y; cv2.z = vscale*cv2.z + ns*(c_real)r.z;
                } else { cv2.x *= vscale; cv2.y *= vscale; cv2.z *= vscale; }
                old2.x += halfdt*cv2.x; old2.y += halfdt*cv2.y; old2.z += halfdt*cv2.z;
            }
            if (atoms.w != -1 && invM3 != (c_real)0.0) {
                old3 = make_c_real3(halfdt*cv3.x, halfdt*cv3.y, halfdt*cv3.z);
                if (noisescale != (c_real)0.0) {
                    float3 r = philoxGaussian3((unsigned int)atoms.w, rngStep, rngSeed);
                    c_real ns = noisescale * c_sqrt(invM3);
                    cv3.x = vscale*cv3.x + ns*(c_real)r.x; cv3.y = vscale*cv3.y + ns*(c_real)r.y; cv3.z = vscale*cv3.z + ns*(c_real)r.z;
                } else { cv3.x *= vscale; cv3.y *= vscale; cv3.z *= vscale; }
                old3.x += halfdt*cv3.x; old3.y += halfdt*cv3.y; old3.z += halfdt*cv3.z;
            }

            // Position SHAKE (in c_real).
            c_real3 xp0 = old0, xp1 = old1, xp2 = old2, xp3 = old3;
            c_real ld1 = d2 - rij1sq;
            c_real ld2 = d2 - rij2sq;
            c_real ld3 = d2 - rij3sq;
            c_real d2tol = d2 * tol;
            converged = false;
            iteration = 0;
            while (iteration < 15 && !converged) {
                converged = true;
                c_real3 rpij = make_c_real3(xp0.x-xp1.x, xp0.y-xp1.y, xp0.z-xp1.z);
                c_real rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                c_real rrpr = rij1.x*rpij.x + rij1.y*rpij.y + rij1.z*rpij.z;
                c_real err = ld1 - (c_real)2.0*rrpr - rpsqij;
                if (c_fabs(err) >= d2tol) {
                    c_real acor = err * avgMass * c_rcp(rrpr + rij1sq);
                    c_real3 dr = rij1*acor;
                    xp0.x += dr.x*invMassCentral; xp0.y += dr.y*invMassCentral; xp0.z += dr.z*invMassCentral;
                    xp1.x -= dr.x*invMassPeripheral; xp1.y -= dr.y*invMassPeripheral; xp1.z -= dr.z*invMassPeripheral;
                    converged = false;
                }
                if (atoms.z != -1) {
                    rpij = make_c_real3(xp0.x-xp2.x, xp0.y-xp2.y, xp0.z-xp2.z);
                    rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                    rrpr = rij2.x*rpij.x + rij2.y*rpij.y + rij2.z*rpij.z;
                    err = ld2 - (c_real)2.0*rrpr - rpsqij;
                    if (c_fabs(err) >= d2tol) {
                        c_real acor = err * avgMass * c_rcp(rrpr + rij2sq);
                        c_real3 dr = rij2*acor;
                        xp0.x += dr.x*invMassCentral; xp0.y += dr.y*invMassCentral; xp0.z += dr.z*invMassCentral;
                        xp2.x -= dr.x*invMassPeripheral; xp2.y -= dr.y*invMassPeripheral; xp2.z -= dr.z*invMassPeripheral;
                        converged = false;
                    }
                }
                if (atoms.w != -1) {
                    rpij = make_c_real3(xp0.x-xp3.x, xp0.y-xp3.y, xp0.z-xp3.z);
                    rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                    rrpr = rij3.x*rpij.x + rij3.y*rpij.y + rij3.z*rpij.z;
                    err = ld3 - (c_real)2.0*rrpr - rpsqij;
                    if (c_fabs(err) >= d2tol) {
                        c_real acor = err * avgMass * c_rcp(rrpr + rij3sq);
                        c_real3 dr = rij3*acor;
                        xp0.x += dr.x*invMassCentral; xp0.y += dr.y*invMassCentral; xp0.z += dr.z*invMassCentral;
                        xp3.x -= dr.x*invMassPeripheral; xp3.y -= dr.y*invMassPeripheral; xp3.z -= dr.z*invMassPeripheral;
                        converged = false;
                    }
                }
                iteration++;
            }

            // Part 3: velocity constraint correction + FP64 position accumulation.
            if (invM0 != (c_real)0.0) {
                cv0.x += (xp0.x - old0.x)*invDt; cv0.y += (xp0.y - old0.y)*invDt; cv0.z += (xp0.z - old0.z)*invDt;
                velm[atoms.x] = make_mixed4((mixed)cv0.x, (mixed)cv0.y, (mixed)cv0.z, v0m.w);
#ifdef USE_FAST_FORCE
                if (doAccumCM) {
                    c_real m = c_rcp(invM0);
                    accumCMx += m*cv0.x; accumCMy += m*cv0.y; accumCMz += m*cv0.z;
                }
#endif
#ifdef USE_MIXED_PRECISION
                storePosLM(posq, posqCorrection, atoms.x, pos0.x + (mixed)xp0.x, pos0.y + (mixed)xp0.y, pos0.z + (mixed)xp0.z, q0);
#else
                storePosLM(posq, atoms.x, pos0.x + (mixed)xp0.x, pos0.y + (mixed)xp0.y, pos0.z + (mixed)xp0.z, q0);
#endif
            }
            if (invM1 != (c_real)0.0) {
                cv1.x += (xp1.x - old1.x)*invDt; cv1.y += (xp1.y - old1.y)*invDt; cv1.z += (xp1.z - old1.z)*invDt;
                velm[atoms.y] = make_mixed4((mixed)cv1.x, (mixed)cv1.y, (mixed)cv1.z, v1m.w);
#ifdef USE_FAST_FORCE
                if (doAccumCM) {
                    c_real m = c_rcp(invM1);
                    accumCMx += m*cv1.x; accumCMy += m*cv1.y; accumCMz += m*cv1.z;
                }
#endif
#ifdef USE_MIXED_PRECISION
                storePosLM(posq, posqCorrection, atoms.y, pos1.x + (mixed)xp1.x, pos1.y + (mixed)xp1.y, pos1.z + (mixed)xp1.z, q1);
#else
                storePosLM(posq, atoms.y, pos1.x + (mixed)xp1.x, pos1.y + (mixed)xp1.y, pos1.z + (mixed)xp1.z, q1);
#endif
            }
            if (atoms.z != -1 && invM2 != (c_real)0.0) {
                cv2.x += (xp2.x - old2.x)*invDt; cv2.y += (xp2.y - old2.y)*invDt; cv2.z += (xp2.z - old2.z)*invDt;
                velm[atoms.z] = make_mixed4((mixed)cv2.x, (mixed)cv2.y, (mixed)cv2.z, v2m.w);
#ifdef USE_FAST_FORCE
                if (doAccumCM) {
                    c_real m = c_rcp(invM2);
                    accumCMx += m*cv2.x; accumCMy += m*cv2.y; accumCMz += m*cv2.z;
                }
#endif
#ifdef USE_MIXED_PRECISION
                storePosLM(posq, posqCorrection, atoms.z, pos2.x + (mixed)xp2.x, pos2.y + (mixed)xp2.y, pos2.z + (mixed)xp2.z, q2);
#else
                storePosLM(posq, atoms.z, pos2.x + (mixed)xp2.x, pos2.y + (mixed)xp2.y, pos2.z + (mixed)xp2.z, q2);
#endif
            }
            if (atoms.w != -1 && invM3 != (c_real)0.0) {
                cv3.x += (xp3.x - old3.x)*invDt; cv3.y += (xp3.y - old3.y)*invDt; cv3.z += (xp3.z - old3.z)*invDt;
                velm[atoms.w] = make_mixed4((mixed)cv3.x, (mixed)cv3.y, (mixed)cv3.z, v3m.w);
#ifdef USE_FAST_FORCE
                if (doAccumCM) {
                    c_real m = c_rcp(invM3);
                    accumCMx += m*cv3.x; accumCMy += m*cv3.y; accumCMz += m*cv3.z;
                }
#endif
#ifdef USE_MIXED_PRECISION
                storePosLM(posq, posqCorrection, atoms.w, pos3.x + (mixed)xp3.x, pos3.y + (mixed)xp3.y, pos3.z + (mixed)xp3.z, q3);
#else
                storePosLM(posq, atoms.w, pos3.x + (mixed)xp3.x, pos3.y + (mixed)xp3.y, pos3.z + (mixed)xp3.z, q3);
#endif
            }
#endif
        }
        else if (tid < settleEnd) {
#if HAS_SETTLE
            int wi = tid - shakeEnd;
            if (wi >= numSettle)
                continue;
            int4 atoms = settleAtoms[wi];
            int a0 = atoms.x, a1 = atoms.y, a2 = atoms.z, type = atoms.w;
            mixed4 sc0 = settlePrecomp[3*type];
            mixed4 sc1 = settlePrecomp[3*type + 1];
            mixed4 sc2 = settlePrecomp[3*type + 2];
            real q0, q1, q2;
#ifdef USE_MIXED_PRECISION
            mixed3 apos0 = loadPosLM(posq, posqCorrection, a0, q0);
            mixed3 apos1 = loadPosLM(posq, posqCorrection, a1, q1);
            mixed3 apos2 = loadPosLM(posq, posqCorrection, a2, q2);
#else
            mixed3 apos0 = loadPosLM(posq, a0, q0);
            mixed3 apos1 = loadPosLM(posq, a1, q1);
            mixed3 apos2 = loadPosLM(posq, a2, q2);
#endif
            c_real xb0 = (c_real)(apos1.x - apos0.x), yb0 = (c_real)(apos1.y - apos0.y), zb0 = (c_real)(apos1.z - apos0.z);
            c_real xc0 = (c_real)(apos2.x - apos0.x), yc0 = (c_real)(apos2.y - apos0.y), zc0 = (c_real)(apos2.z - apos0.z);

            // Part 1: velocity step from forces (in c_real).
            mixed4 v0m = velm[a0];
            mixed4 v1m = velm[a1];
            mixed4 v2m = velm[a2];
#ifdef USE_FAST_FORCE
            v0m.x -= cmVx; v0m.y -= cmVy; v0m.z -= cmVz;
            v1m.x -= cmVx; v1m.y -= cmVy; v1m.z -= cmVz;
            v2m.x -= cmVx; v2m.y -= cmVy; v2m.z -= cmVz;
#endif
            c_real invM0 = (c_real)v0m.w, invM1 = (c_real)v1m.w, invM2 = (c_real)v2m.w;
#ifdef USE_FAST_FORCE
            c_real3 dv0 = loadAndZeroForceLM(a0, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM0);
            c_real3 dv1 = loadAndZeroForceLM(a1, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM1);
            c_real3 dv2 = loadAndZeroForceLM(a2, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM2);
            c_real3 v0 = make_c_real3((c_real)v0m.x + dv0.x, (c_real)v0m.y + dv0.y, (c_real)v0m.z + dv0.z);
            c_real3 v1 = make_c_real3((c_real)v1m.x + dv1.x, (c_real)v1m.y + dv1.y, (c_real)v1m.z + dv1.z);
            c_real3 v2 = make_c_real3((c_real)v2m.x + dv2.x, (c_real)v2m.y + dv2.y, (c_real)v2m.z + dv2.z);
#else
            c_real fs0 = fscale * invM0, fs1 = fscale * invM1, fs2 = fscale * invM2;
            c_real3 v0 = make_c_real3((c_real)v0m.x + fs0 * (c_real)force[a0],
                                      (c_real)v0m.y + fs0 * (c_real)force[a0 + paddedNumAtoms],
                                      (c_real)v0m.z + fs0 * (c_real)force[a0 + paddedNumAtoms*2]);
            c_real3 v1 = make_c_real3((c_real)v1m.x + fs1 * (c_real)force[a1],
                                      (c_real)v1m.y + fs1 * (c_real)force[a1 + paddedNumAtoms],
                                      (c_real)v1m.z + fs1 * (c_real)force[a1 + paddedNumAtoms*2]);
            c_real3 v2 = make_c_real3((c_real)v2m.x + fs2 * (c_real)force[a2],
                                      (c_real)v2m.y + fs2 * (c_real)force[a2 + paddedNumAtoms],
                                      (c_real)v2m.z + fs2 * (c_real)force[a2 + paddedNumAtoms*2]);
#endif

            // Velocity SETTLE (relative bond geometry in c_real).
            c_real mA = (c_real)sc0.x, mB = (c_real)sc0.y, mC = (c_real)sc0.z, invTotalMass = (c_real)sc0.w;
            c_real mABCinv = (c_real)sc2.z, mSum = (c_real)sc2.w;
            c_real3 eAB = make_c_real3(xb0, yb0, zb0);
            c_real3 eBC = make_c_real3(xc0 - xb0, yc0 - yb0, zc0 - zb0);
            c_real3 eCA = make_c_real3(-xc0, -yc0, -zc0);
            eAB *= c_rsqrt(eAB.x*eAB.x + eAB.y*eAB.y + eAB.z*eAB.z);
            eBC *= c_rsqrt(eBC.x*eBC.x + eBC.y*eBC.y + eBC.z*eBC.z);
            eCA *= c_rsqrt(eCA.x*eCA.x + eCA.y*eCA.y + eCA.z*eCA.z);
            c_real vAB = (v1.x-v0.x)*eAB.x + (v1.y-v0.y)*eAB.y + (v1.z-v0.z)*eAB.z;
            c_real vBC = (v2.x-v1.x)*eBC.x + (v2.y-v1.y)*eBC.y + (v2.z-v1.z)*eBC.z;
            c_real vCA = (v0.x-v2.x)*eCA.x + (v0.y-v2.y)*eCA.y + (v0.z-v2.z)*eCA.z;
            c_real cA = -(eAB.x*eCA.x + eAB.y*eCA.y + eAB.z*eCA.z);
            c_real cB = -(eAB.x*eBC.x + eAB.y*eBC.y + eAB.z*eBC.z);
            c_real cC = -(eBC.x*eCA.x + eBC.y*eCA.y + eBC.z*eCA.z);
            c_real s2A = (c_real)1.0 - cA*cA;
            c_real s2B = (c_real)1.0 - cB*cB;
            c_real s2C = (c_real)1.0 - cC*cC;
            c_real denom = (((s2A*mB+s2B*mA)*mC+(s2A*mB*mB+(c_real)2.0*(cA*cB*cC+(c_real)1.0)*mA*mB+s2B*mA*mA))*mC+s2C*mA*mB*(mA+mB))*mABCinv;
            c_real invDenom = c_rcp(denom);
            c_real tab = ((cB*cC*mA-cA*mB-cA*mC)*vCA + (cA*cC*mB-cB*mC-cB*mA)*vBC + (s2C*mA*mA*mB*mB*mABCinv+mSum)*vAB)*invDenom;
            c_real tbc = ((cA*cB*mC-cC*mB-cC*mA)*vCA + (s2A*mB*mB*mC*mC*mABCinv+mSum)*vBC + (cA*cC*mB-cB*mA-cB*mC)*vAB)*invDenom;
            c_real tca = ((s2B*mA*mA*mC*mC*mABCinv+mSum)*vCA + (cA*cB*mC-cC*mB-cC*mA)*vBC + (cB*cC*mA-cA*mB-cA*mC)*vAB)*invDenom;
            v0.x += (tab*eAB.x - tca*eCA.x)*invM0; v0.y += (tab*eAB.y - tca*eCA.y)*invM0; v0.z += (tab*eAB.z - tca*eCA.z)*invM0;
            v1.x += (tbc*eBC.x - tab*eAB.x)*invM1; v1.y += (tbc*eBC.y - tab*eAB.y)*invM1; v1.z += (tbc*eBC.z - tab*eAB.z)*invM1;
            v2.x += (tca*eCA.x - tbc*eBC.x)*invM2; v2.y += (tca*eCA.y - tbc*eBC.y)*invM2; v2.z += (tca*eCA.z - tbc*eBC.z)*invM2;

            // Part 2: half step + OU thermostat + half step.
            c_real3 old0 = make_c_real3(halfdt*v0.x, halfdt*v0.y, halfdt*v0.z);
            c_real3 old1 = make_c_real3(halfdt*v1.x, halfdt*v1.y, halfdt*v1.z);
            c_real3 old2 = make_c_real3(halfdt*v2.x, halfdt*v2.y, halfdt*v2.z);
            if (noisescale != (c_real)0.0) {
                float g0, g1, g2, g3, g4, g5, g6, g7, g8;
                philoxGaussian9((unsigned int)a0, rngStep, rngSeed, g0, g1, g2, g3, g4, g5, g6, g7, g8);
                c_real ns0 = noisescale * c_sqrt(invM0);
                c_real ns1 = noisescale * c_sqrt(invM1);
                c_real ns2 = noisescale * c_sqrt(invM2);
                v0.x = vscale*v0.x + ns0*(c_real)g0; v0.y = vscale*v0.y + ns0*(c_real)g1; v0.z = vscale*v0.z + ns0*(c_real)g2;
                v1.x = vscale*v1.x + ns1*(c_real)g3; v1.y = vscale*v1.y + ns1*(c_real)g4; v1.z = vscale*v1.z + ns1*(c_real)g5;
                v2.x = vscale*v2.x + ns2*(c_real)g6; v2.y = vscale*v2.y + ns2*(c_real)g7; v2.z = vscale*v2.z + ns2*(c_real)g8;
            }
            else {
                v0.x *= vscale; v0.y *= vscale; v0.z *= vscale;
                v1.x *= vscale; v1.y *= vscale; v1.z *= vscale;
                v2.x *= vscale; v2.y *= vscale; v2.z *= vscale;
            }
            old0.x += halfdt*v0.x; old0.y += halfdt*v0.y; old0.z += halfdt*v0.z;
            old1.x += halfdt*v1.x; old1.y += halfdt*v1.y; old1.z += halfdt*v1.z;
            old2.x += halfdt*v2.x; old2.y += halfdt*v2.y; old2.z += halfdt*v2.z;

            // Position SETTLE (in c_real).
            c_real xcom = (old0.x*mA + (xb0+old1.x)*mB + (xc0+old2.x)*mC) * invTotalMass;
            c_real ycom = (old0.y*mA + (yb0+old1.y)*mB + (yc0+old2.y)*mC) * invTotalMass;
            c_real zcom = (old0.z*mA + (zb0+old1.z)*mB + (zc0+old2.z)*mC) * invTotalMass;
            c_real xa1 = old0.x - xcom, ya1 = old0.y - ycom, za1 = old0.z - zcom;
            c_real xb1 = xb0 + old1.x - xcom, yb1 = yb0 + old1.y - ycom, zb1 = zb0 + old1.z - zcom;
            c_real xc1 = xc0 + old2.x - xcom, yc1 = yc0 + old2.y - ycom, zc1 = zc0 + old2.z - zcom;

            c_real xaksZd = yb0*zc0 - zb0*yc0;
            c_real yaksZd = zb0*xc0 - xb0*zc0;
            c_real zaksZd = xb0*yc0 - yb0*xc0;
            c_real xaksXd = ya1*zaksZd - za1*yaksZd;
            c_real yaksXd = za1*xaksZd - xa1*zaksZd;
            c_real zaksXd = xa1*yaksZd - ya1*xaksZd;
            c_real xaksYd = yaksZd*zaksXd - zaksZd*yaksXd;
            c_real yaksYd = zaksZd*xaksXd - xaksZd*zaksXd;
            c_real zaksYd = xaksZd*yaksXd - yaksZd*xaksXd;

            c_real invAxlng = c_rsqrt(xaksXd*xaksXd + yaksXd*yaksXd + zaksXd*zaksXd);
            c_real invAylng = c_rsqrt(xaksYd*xaksYd + yaksYd*yaksYd + zaksYd*zaksYd);
            c_real invAzlng = c_rsqrt(xaksZd*xaksZd + yaksZd*yaksZd + zaksZd*zaksZd);
            c_real trns11 = xaksXd*invAxlng, trns21 = yaksXd*invAxlng, trns31 = zaksXd*invAxlng;
            c_real trns12 = xaksYd*invAylng, trns22 = yaksYd*invAylng, trns32 = zaksYd*invAylng;
            c_real trns13 = xaksZd*invAzlng, trns23 = yaksZd*invAzlng, trns33 = zaksZd*invAzlng;

            c_real xb0d = trns11*xb0 + trns21*yb0 + trns31*zb0;
            c_real yb0d = trns12*xb0 + trns22*yb0 + trns32*zb0;
            c_real xc0d = trns11*xc0 + trns21*yc0 + trns31*zc0;
            c_real yc0d = trns12*xc0 + trns22*yc0 + trns32*zc0;
            c_real za1d = trns13*xa1 + trns23*ya1 + trns33*za1;
            c_real xb1d = trns11*xb1 + trns21*yb1 + trns31*zb1;
            c_real yb1d = trns12*xb1 + trns22*yb1 + trns32*zb1;
            c_real zb1d = trns13*xb1 + trns23*yb1 + trns33*zb1;
            c_real xc1d = trns11*xc1 + trns21*yc1 + trns31*zc1;
            c_real yc1d = trns12*xc1 + trns22*yc1 + trns32*zc1;
            c_real zc1d = trns13*xc1 + trns23*yc1 + trns33*zc1;

            c_real ra = (c_real)sc1.x, rb = (c_real)sc1.y, rc = (c_real)sc1.z, invRa = (c_real)sc1.w;
            c_real inv2Rc = (c_real)sc2.x, dHH2 = (c_real)sc2.y;
            c_real sinphi = za1d * invRa;
            c_real cosphi = c_sqrt((c_real)1.0 - sinphi*sinphi);
            c_real sinpsi = (zb1d - zc1d) * inv2Rc * c_rcp(cosphi);
            c_real cospsi = c_sqrt((c_real)1.0 - sinpsi*sinpsi);

            c_real ya2d =  ra*cosphi;
            c_real xb2d = -rc*cospsi;
            c_real yb2d = -rb*cosphi - rc*sinpsi*sinphi;
            c_real yc2d = -rb*cosphi + rc*sinpsi*sinphi;
            c_real xb2d2 = xb2d*xb2d;
            c_real hh2 = (c_real)4.0*xb2d2 + (yb2d-yc2d)*(yb2d-yc2d) + (zb1d-zc1d)*(zb1d-zc1d);
            c_real deltx = (c_real)2.0*xb2d + c_sqrt((c_real)4.0*xb2d2 - hh2 + dHH2);
            xb2d -= deltx*(c_real)0.5;

            c_real alpha = xb2d*(xb0d-xc0d) + yb0d*yb2d + yc0d*yc2d;
            c_real beta = xb2d*(yc0d-yb0d) + xb0d*yb2d + xc0d*yc2d;
            c_real gamma = xb0d*yb1d - xb1d*yb0d + xc0d*yc1d - xc1d*yc0d;
            c_real al2be2 = alpha*alpha + beta*beta;
            c_real sintheta = (alpha*gamma - beta*c_sqrt(al2be2 - gamma*gamma)) * c_rcp(al2be2);
            c_real costheta = c_sqrt((c_real)1.0 - sintheta*sintheta);

            c_real xa3d = -ya2d*sintheta, ya3d = ya2d*costheta, za3d = za1d;
            c_real xb3d =  xb2d*costheta - yb2d*sintheta, yb3d = xb2d*sintheta + yb2d*costheta, zb3d = zb1d;
            c_real xc3d = -xb2d*costheta - yc2d*sintheta, yc3d = -xb2d*sintheta + yc2d*costheta, zc3d = zc1d;

            c_real xp0x = xcom + trns11*xa3d + trns12*ya3d + trns13*za3d;
            c_real xp0y = ycom + trns21*xa3d + trns22*ya3d + trns23*za3d;
            c_real xp0z = zcom + trns31*xa3d + trns32*ya3d + trns33*za3d;
            c_real xp1x = xcom + trns11*xb3d + trns12*yb3d + trns13*zb3d - xb0;
            c_real xp1y = ycom + trns21*xb3d + trns22*yb3d + trns23*zb3d - yb0;
            c_real xp1z = zcom + trns31*xb3d + trns32*yb3d + trns33*zb3d - zb0;
            c_real xp2x = xcom + trns11*xc3d + trns12*yc3d + trns13*zc3d - xc0;
            c_real xp2y = ycom + trns21*xc3d + trns22*yc3d + trns23*zc3d - yc0;
            c_real xp2z = zcom + trns31*xc3d + trns32*yc3d + trns33*zc3d - zc0;

            // Part 3: velocity constraint correction + FP64 position accumulation.
            v0.x += (xp0x - old0.x)*invDt; v0.y += (xp0y - old0.y)*invDt; v0.z += (xp0z - old0.z)*invDt;
            v1.x += (xp1x - old1.x)*invDt; v1.y += (xp1y - old1.y)*invDt; v1.z += (xp1z - old1.z)*invDt;
            v2.x += (xp2x - old2.x)*invDt; v2.y += (xp2y - old2.y)*invDt; v2.z += (xp2z - old2.z)*invDt;
            velm[a0] = make_mixed4((mixed)v0.x, (mixed)v0.y, (mixed)v0.z, v0m.w);
            velm[a1] = make_mixed4((mixed)v1.x, (mixed)v1.y, (mixed)v1.z, v1m.w);
            velm[a2] = make_mixed4((mixed)v2.x, (mixed)v2.y, (mixed)v2.z, v2m.w);
#ifdef USE_FAST_FORCE
            if (doAccumCM) {
                accumCMx += mA*v0.x + mB*v1.x + mC*v2.x;
                accumCMy += mA*v0.y + mB*v1.y + mC*v2.y;
                accumCMz += mA*v0.z + mB*v1.z + mC*v2.z;
            }
#endif
#ifdef USE_MIXED_PRECISION
            storePosLM(posq, posqCorrection, a0, apos0.x + (mixed)xp0x, apos0.y + (mixed)xp0y, apos0.z + (mixed)xp0z, q0);
            storePosLM(posq, posqCorrection, a1, apos1.x + (mixed)xp1x, apos1.y + (mixed)xp1y, apos1.z + (mixed)xp1z, q1);
            storePosLM(posq, posqCorrection, a2, apos2.x + (mixed)xp2x, apos2.y + (mixed)xp2y, apos2.z + (mixed)xp2z, q2);
#else
            storePosLM(posq, a0, apos0.x + (mixed)xp0x, apos0.y + (mixed)xp0y, apos0.z + (mixed)xp0z, q0);
            storePosLM(posq, a1, apos1.x + (mixed)xp1x, apos1.y + (mixed)xp1y, apos1.z + (mixed)xp1z, q1);
            storePosLM(posq, a2, apos2.x + (mixed)xp2x, apos2.y + (mixed)xp2y, apos2.z + (mixed)xp2z, q2);
#endif
#endif
        }
        else {
#if HAS_UNCONSTRAINED
            int ui = tid - settleEnd;
            int atom = unconstrainedAtoms[ui];
            mixed4 vm = velm[atom];
            c_real invM = (c_real)vm.w;
            if (invM == (c_real)0.0)
                continue;
#ifdef USE_FAST_FORCE
            vm.x -= cmVx; vm.y -= cmVy; vm.z -= cmVz;
            c_real3 dv = loadAndZeroForceLM(atom, paddedNumAtoms, force, fastForce, pmeForce, readLongForce, clearInPlace, zeroLongForce, fscale, dt, invM);
            c_real vx = (c_real)vm.x + dv.x;
            c_real vy = (c_real)vm.y + dv.y;
            c_real vz = (c_real)vm.z + dv.z;
#else
            c_real fs = fscale * invM;
            c_real vx = (c_real)vm.x + fs * (c_real)force[atom];
            c_real vy = (c_real)vm.y + fs * (c_real)force[atom + paddedNumAtoms];
            c_real vz = (c_real)vm.z + fs * (c_real)force[atom + paddedNumAtoms*2];
#endif
            c_real dx = halfdt * vx;
            c_real dy = halfdt * vy;
            c_real dz = halfdt * vz;
            if (noisescale != (c_real)0.0) {
                float3 r = philoxGaussian3((unsigned int)atom, rngStep, rngSeed);
                c_real ns = noisescale * c_sqrt(invM);
                vx = vscale*vx + ns*(c_real)r.x;
                vy = vscale*vy + ns*(c_real)r.y;
                vz = vscale*vz + ns*(c_real)r.z;
            }
            else {
                vx *= vscale; vy *= vscale; vz *= vscale;
            }
            dx += halfdt * vx;
            dy += halfdt * vy;
            dz += halfdt * vz;
            velm[atom] = make_mixed4((mixed)vx, (mixed)vy, (mixed)vz, vm.w);
#ifdef USE_FAST_FORCE
            if (doAccumCM) {
                c_real m = c_rcp(invM);
                accumCMx += m*vx; accumCMy += m*vy; accumCMz += m*vz;
            }
#endif
            real q;
#ifdef USE_MIXED_PRECISION
            mixed3 pos = loadPosLM(posq, posqCorrection, atom, q);
            storePosLM(posq, posqCorrection, atom, pos.x + (mixed)dx, pos.y + (mixed)dy, pos.z + (mixed)dz, q);
#else
            mixed3 pos = loadPosLM(posq, atom, q);
            storePosLM(posq, atom, pos.x + (mixed)dx, pos.y + (mixed)dy, pos.z + (mixed)dz, q);
#endif
#endif
        }
    }
#ifdef USE_FAST_FORCE
    if (doAccumCM) {
        double dCMx = (double)accumCMx, dCMy = (double)accumCMy, dCMz = (double)accumCMz;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dCMx += __shfl_xor_sync(0xffffffff, dCMx, off);
            dCMy += __shfl_xor_sync(0xffffffff, dCMy, off);
            dCMz += __shfl_xor_sync(0xffffffff, dCMz, off);
        }
        LOCAL double sCMx[8], sCMy[8], sCMz[8];
        const int lane = LOCAL_ID & 31;
        const int warpId = LOCAL_ID >> 5;
        if (lane == 0) {
            sCMx[warpId] = dCMx; sCMy[warpId] = dCMy; sCMz[warpId] = dCMz;
        }
        SYNC_THREADS;
        if (LOCAL_ID == 0) {
            int nw = LOCAL_SIZE >> 5;
            double bx = 0.0, by = 0.0, bz = 0.0;
            for (int w = 0; w < nw; w++) {
                bx += sCMx[w]; by += sCMy[w]; bz += sCMz[w];
            }
            atomicAdd(&cmState[1].x, bx);
            atomicAdd(&cmState[1].y, by);
            atomicAdd(&cmState[1].z, bz);
        }
    }
    else {
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0) {
        if (doAccumCM)
            __threadfence();
        if (atomicAdd(&doneBlocks[0], 1) == (int)NUM_GROUPS - 1) {
            doneBlocks[0] = 0;
            rngStepBuf[0]++;
            if (zeroLongForce)
                longForceDirty[0] = 0;
            const volatile double* vcm = (const volatile double*)cmState;
            double aw = vcm[7];
            if (aw != 0.0) {
                double ax = vcm[4], ay = vcm[5], az = vcm[6];
                double invM = vcm[3];
                cmState[0] = make_double4(ax * invM, ay * invM, az * invM, invM);
                cmState[1] = make_double4(0.0, 0.0, 0.0, 1.0);
            }
        }
    }
#endif
}
