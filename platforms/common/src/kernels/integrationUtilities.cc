/**
 * Generate random numbers
 */
KERNEL void generateRandomNumbers(int numValues, GLOBAL float4* RESTRICT random, GLOBAL uint4* RESTRICT seed) {
    int index = GLOBAL_ID;
    uint4 state = seed[index];
    unsigned int carry = 0;
    while (index < numValues) {
        float4 value;

        // Generate first two values.

        state.x = state.x * 69069 + 1;
        state.y ^= state.y << 13;
        state.y ^= state.y >> 17;
        state.y ^= state.y << 5;
        unsigned int k = (state.z >> 2) + (state.w >> 3) + (carry >> 2);
        unsigned int m = state.w + state.w + state.z + carry;
        state.z = state.w;
        state.w = m;
        carry = k >> 30;
        float x1 = (float)max(state.x + state.y + state.w, 0x00000001u) / (float)0xffffffff;
        state.x = state.x * 69069 + 1;
        state.y ^= state.y << 13;
        state.y ^= state.y >> 17;
        state.y ^= state.y << 5;
        x1 = SQRT(-2.0f * LOG(x1));
        k = (state.z >> 2) + (state.w >> 3) + (carry >> 2);
        m = state.w + state.w + state.z + carry;
        state.z = state.w;
        state.w = m;
        carry = k >> 30;
        float x2 = (float)(state.x + state.y + state.w) / (float)0xffffffff;
        value.x = x1 * COS(2.0f * 3.14159265f * x2);
        value.y = x1 * SIN(2.0f * 3.14159265f * x2);

        // Generate next two values.

        state.x = state.x * 69069 + 1;
        state.y ^= state.y << 13;
        state.y ^= state.y >> 17;
        state.y ^= state.y << 5;
        k = (state.z >> 2) + (state.w >> 3) + (carry >> 2);
        m = state.w + state.w + state.z + carry;
        state.z = state.w;
        state.w = m;
        carry = k >> 30;
        float x3 = (float)max(state.x + state.y + state.w, 0x00000001u) / (float)0xffffffff;
        state.x = state.x * 69069 + 1;
        state.y ^= state.y << 13;
        state.y ^= state.y >> 17;
        state.y ^= state.y << 5;
        x3 = SQRT(-2.0f * LOG(x3));
        k = (state.z >> 2) + (state.w >> 3) + (carry >> 2);
        m = state.w + state.w + state.z + carry;
        state.z = state.w;
        state.w = m;
        carry = k >> 30;
        float x4 = (float)(state.x + state.y + state.w) / (float)0xffffffff;
        value.z = x3 * COS(2.0f * 3.14159265f * x4);
        value.w = x3 * SIN(2.0f * 3.14159265f * x4);

        // Record the values.

        random[index] = value;
        index += GLOBAL_SIZE;
    }
    seed[GLOBAL_ID] = state;
}

#if defined(__CUDACC__) && (defined(USE_MIXED_PRECISION) || defined(USE_DOUBLE_PRECISION))
inline DEVICE mixed fastRcpM(mixed x) {
    mixed y = (mixed) __frcp_rn((float) x);
    return y * fma(-x, y, 2.0);
}
inline DEVICE mixed fastRsqrtM(mixed x) {
    mixed y = (mixed) rsqrtf((float) x);
    return y * fma(-0.5 * x * y, y, 1.5);
}
inline DEVICE mixed fastSqrtM(mixed x) {
    return (x > 1e-30) ? (x * fastRsqrtM(x)) : SQRT(x);
}
#else
inline DEVICE mixed fastRcpM(mixed x) { return RECIP(x); }
inline DEVICE mixed fastRsqrtM(mixed x) { return RSQRT(x); }
inline DEVICE mixed fastSqrtM(mixed x) { return SQRT(x); }
#endif

/**
 * Load the position of a particle.
 */
inline DEVICE mixed4 loadPos(GLOBAL const real4* RESTRICT posq, GLOBAL const real4* RESTRICT posqCorrection, int index) {
#ifdef USE_MIXED_PRECISION
    real4 pos1 = posq[index];
    real4 pos2 = posqCorrection[index];
    return make_mixed4(pos1.x+(mixed)pos2.x, pos1.y+(mixed)pos2.y, pos1.z+(mixed)pos2.z, pos1.w);
#else
    return posq[index];
#endif
}

/**
 * Store the position of a particle.
 */
inline DEVICE void storePos(GLOBAL real4* RESTRICT posq, GLOBAL real4* RESTRICT posqCorrection, int index, mixed4 pos) {
#ifdef USE_MIXED_PRECISION
    posq[index] = make_real4((real) pos.x, (real) pos.y, (real) pos.z, (real) pos.w);
    posqCorrection[index] = make_real4(pos.x-(real) pos.x, pos.y-(real) pos.y, pos.z-(real) pos.z, 0);
#else
    posq[index] = pos;
#endif
}

/**
 * Enforce constraints on SHAKE clusters
 */
KERNEL void applyShakeToPositions(int numClusters, mixed tol, GLOBAL const real4* RESTRICT oldPos,
        GLOBAL mixed4* RESTRICT posDelta, GLOBAL const int4* RESTRICT clusterAtoms, GLOBAL const float4* RESTRICT clusterParams
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifndef USE_MIXED_PRECISION
        GLOBAL real4* posqCorrection = 0;
#endif
    int index = GLOBAL_ID;
    while (index < numClusters) {
        // Load the data for this cluster.

        int4 atoms = clusterAtoms[index];
        float4 params = clusterParams[index];
        mixed4 pos = loadPos(oldPos, posqCorrection, atoms.x);
        mixed4 xpi = posDelta[atoms.x];
        mixed4 pos1 = loadPos(oldPos, posqCorrection, atoms.y);
        mixed4 xpj1 = posDelta[atoms.y];
        mixed4 pos2 = make_mixed4(0);
        mixed4 xpj2 = make_mixed4(0);
        float invMassCentral = params.x;
        float avgMass = params.y;
        float d2 = params.z;
        float invMassPeripheral = params.w;
        if (atoms.z != -1) {
            pos2 = loadPos(oldPos, posqCorrection, atoms.z);
            xpj2 = posDelta[atoms.z];
        }
        mixed4 pos3 = make_mixed4(0);
        mixed4 xpj3 = make_mixed4(0);
        if (atoms.w != -1) {
            pos3 = loadPos(oldPos, posqCorrection, atoms.w);
            xpj3 = posDelta[atoms.w];
        }
#if defined(__CUDACC__) && !defined(USE_DOUBLE_PRECISION)
        if (tol >= (mixed)9.9e-7) {
            float3 rij1 = make_float3((float)(pos.x - pos1.x), (float)(pos.y - pos1.y), (float)(pos.z - pos1.z));
            float3 rij2 = (atoms.z != -1) ? make_float3((float)(pos.x - pos2.x), (float)(pos.y - pos2.y), (float)(pos.z - pos2.z)) : make_float3(0.0f, 0.0f, 0.0f);
            float3 rij3 = (atoms.w != -1) ? make_float3((float)(pos.x - pos3.x), (float)(pos.y - pos3.y), (float)(pos.z - pos3.z)) : make_float3(0.0f, 0.0f, 0.0f);
            float rij1sq = rij1.x*rij1.x + rij1.y*rij1.y + rij1.z*rij1.z;
            float rij2sq = rij2.x*rij2.x + rij2.y*rij2.y + rij2.z*rij2.z;
            float rij3sq = rij3.x*rij3.x + rij3.y*rij3.y + rij3.z*rij3.z;
            float ld1 = d2 - rij1sq, ld2 = d2 - rij2sq, ld3 = d2 - rij3sq;
            float d2tol = d2 * (float)tol;
            float3 xi = make_float3((float)xpi.x, (float)xpi.y, (float)xpi.z);
            float3 x1 = make_float3((float)xpj1.x, (float)xpj1.y, (float)xpj1.z);
            float3 x2 = make_float3((float)xpj2.x, (float)xpj2.y, (float)xpj2.z);
            float3 x3 = make_float3((float)xpj3.x, (float)xpj3.y, (float)xpj3.z);
            bool converged = false;
            int iteration = 0;
            while (iteration < 15 && !converged) {
                converged = true;
                float3 rpij = make_float3(xi.x - x1.x, xi.y - x1.y, xi.z - x1.z);
                float rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                float rrpr = rij1.x*rpij.x + rij1.y*rpij.y + rij1.z*rpij.z;
                float err = ld1 - 2.0f*rrpr - rpsqij;
                if (fabsf(err) >= d2tol) {
                    float acor = err * avgMass * __frcp_rn(rrpr + rij1sq);
                    float3 dr = make_float3(rij1.x*acor, rij1.y*acor, rij1.z*acor);
                    xi.x += dr.x*invMassCentral; xi.y += dr.y*invMassCentral; xi.z += dr.z*invMassCentral;
                    x1.x -= dr.x*invMassPeripheral; x1.y -= dr.y*invMassPeripheral; x1.z -= dr.z*invMassPeripheral;
                    converged = false;
                }
                if (atoms.z != -1) {
                    rpij = make_float3(xi.x - x2.x, xi.y - x2.y, xi.z - x2.z);
                    rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                    rrpr = rij2.x*rpij.x + rij2.y*rpij.y + rij2.z*rpij.z;
                    err = ld2 - 2.0f*rrpr - rpsqij;
                    if (fabsf(err) >= d2tol) {
                        float acor = err * avgMass * __frcp_rn(rrpr + rij2sq);
                        float3 dr = make_float3(rij2.x*acor, rij2.y*acor, rij2.z*acor);
                        xi.x += dr.x*invMassCentral; xi.y += dr.y*invMassCentral; xi.z += dr.z*invMassCentral;
                        x2.x -= dr.x*invMassPeripheral; x2.y -= dr.y*invMassPeripheral; x2.z -= dr.z*invMassPeripheral;
                        converged = false;
                    }
                }
                if (atoms.w != -1) {
                    rpij = make_float3(xi.x - x3.x, xi.y - x3.y, xi.z - x3.z);
                    rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                    rrpr = rij3.x*rpij.x + rij3.y*rpij.y + rij3.z*rpij.z;
                    err = ld3 - 2.0f*rrpr - rpsqij;
                    if (fabsf(err) >= d2tol) {
                        float acor = err * avgMass * __frcp_rn(rrpr + rij3sq);
                        float3 dr = make_float3(rij3.x*acor, rij3.y*acor, rij3.z*acor);
                        xi.x += dr.x*invMassCentral; xi.y += dr.y*invMassCentral; xi.z += dr.z*invMassCentral;
                        x3.x -= dr.x*invMassPeripheral; x3.y -= dr.y*invMassPeripheral; x3.z -= dr.z*invMassPeripheral;
                        converged = false;
                    }
                }
                iteration++;
            }
            posDelta[atoms.x] = make_mixed4((mixed)xi.x, (mixed)xi.y, (mixed)xi.z, xpi.w);
            posDelta[atoms.y] = make_mixed4((mixed)x1.x, (mixed)x1.y, (mixed)x1.z, xpj1.w);
            if (atoms.z != -1)
                posDelta[atoms.z] = make_mixed4((mixed)x2.x, (mixed)x2.y, (mixed)x2.z, xpj2.w);
            if (atoms.w != -1)
                posDelta[atoms.w] = make_mixed4((mixed)x3.x, (mixed)x3.y, (mixed)x3.z, xpj3.w);
            index += GLOBAL_SIZE;
            continue;
        }
#endif

        // Precompute quantities.

        mixed3 rij1 = make_mixed3(pos.x-pos1.x, pos.y-pos1.y, pos.z-pos1.z);
        mixed3 rij2 = make_mixed3(pos.x-pos2.x, pos.y-pos2.y, pos.z-pos2.z);
        mixed3 rij3 = make_mixed3(pos.x-pos3.x, pos.y-pos3.y, pos.z-pos3.z);
        mixed rij1sq = rij1.x*rij1.x + rij1.y*rij1.y + rij1.z*rij1.z;
        mixed rij2sq = rij2.x*rij2.x + rij2.y*rij2.y + rij2.z*rij2.z;
        mixed rij3sq = rij3.x*rij3.x + rij3.y*rij3.y + rij3.z*rij3.z;
        mixed ld1 = d2-rij1sq;
        mixed ld2 = d2-rij2sq;
        mixed ld3 = d2-rij3sq;

        // Iterate until convergence.

        mixed d2tol = (mixed) d2 * tol;
        bool converged = false;
        int iteration = 0;
        while (iteration < 15 && !converged) {
            converged = true;
            mixed3 rpij = make_mixed3(xpi.x-xpj1.x, xpi.y-xpj1.y, xpi.z-xpj1.z);
            mixed rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
            mixed rrpr = rij1.x*rpij.x + rij1.y*rpij.y + rij1.z*rpij.z;
            mixed err = ld1-2.0*rrpr-rpsqij;
            if (fabs(err) >= d2tol) {
                mixed acor = err * avgMass * fastRcpM(rrpr+rij1sq);
                mixed3 dr = rij1*acor;
                xpi.x += dr.x*invMassCentral;
                xpi.y += dr.y*invMassCentral;
                xpi.z += dr.z*invMassCentral;
                xpj1.x -= dr.x*invMassPeripheral;
                xpj1.y -= dr.y*invMassPeripheral;
                xpj1.z -= dr.z*invMassPeripheral;
                converged = false;
            }
            if (atoms.z != -1) {
                rpij = make_mixed3(xpi.x-xpj2.x, xpi.y-xpj2.y, xpi.z-xpj2.z);
                rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                rrpr = rij2.x*rpij.x + rij2.y*rpij.y + rij2.z*rpij.z;
                err = ld2-2.0*rrpr-rpsqij;
                if (fabs(err) >= d2tol) {
                    mixed acor = err * avgMass * fastRcpM(rrpr + rij2sq);
                    mixed3 dr = rij2*acor;
                    xpi.x += dr.x*invMassCentral;
                    xpi.y += dr.y*invMassCentral;
                    xpi.z += dr.z*invMassCentral;
                    xpj2.x -= dr.x*invMassPeripheral;
                    xpj2.y -= dr.y*invMassPeripheral;
                    xpj2.z -= dr.z*invMassPeripheral;
                    converged = false;
                }
            }
            if (atoms.w != -1) {
                rpij = make_mixed3(xpi.x-xpj3.x, xpi.y-xpj3.y, xpi.z-xpj3.z);
                rpsqij = rpij.x*rpij.x + rpij.y*rpij.y + rpij.z*rpij.z;
                rrpr = rij3.x*rpij.x + rij3.y*rpij.y + rij3.z*rpij.z;
                err = ld3 - 2.0*rrpr - rpsqij;
                if (fabs(err) >= d2tol) {
                    mixed acor = err * avgMass * fastRcpM(rrpr+rij3sq);
                    mixed3 dr = rij3*acor;
                    xpi.x += dr.x*invMassCentral;
                    xpi.y += dr.y*invMassCentral;
                    xpi.z += dr.z*invMassCentral;
                    xpj3.x -= dr.x*invMassPeripheral;
                    xpj3.y -= dr.y*invMassPeripheral;
                    xpj3.z -= dr.z*invMassPeripheral;
                    converged = false;
                }
            }
            iteration++;
        }

        // Record the new positions.

        posDelta[atoms.x] = xpi;
        posDelta[atoms.y] = xpj1;
        if (atoms.z != -1)
            posDelta[atoms.z] = xpj2;
        if (atoms.w != -1)
            posDelta[atoms.w] = xpj3;
        index += GLOBAL_SIZE;
    }
}

/**
 * Enforce velocity constraints on SHAKE clusters
 */
KERNEL void applyShakeToVelocities(int numClusters, mixed tol, GLOBAL const real4* RESTRICT oldPos,
        GLOBAL mixed4* RESTRICT posDelta, GLOBAL const int4* RESTRICT clusterAtoms, GLOBAL const float4* RESTRICT clusterParams
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifndef USE_MIXED_PRECISION
        GLOBAL real4* posqCorrection = 0;
#endif
    int index = GLOBAL_ID;
    while (index < numClusters) {
        // Load the data for this cluster.

        int4 atoms = clusterAtoms[index];
        float4 params = clusterParams[index];
        mixed4 pos = loadPos(oldPos, posqCorrection, atoms.x);
        mixed4 xpi = posDelta[atoms.x];
        mixed4 pos1 = loadPos(oldPos, posqCorrection, atoms.y);
        mixed4 xpj1 = posDelta[atoms.y];
        mixed4 pos2 = make_mixed4(0);
        mixed4 xpj2 = make_mixed4(0);
        float invMassCentral = params.x;
        float avgMass = params.y;
        float invMassPeripheral = params.w;
        if (atoms.z != -1) {
            pos2 = loadPos(oldPos, posqCorrection, atoms.z);
            xpj2 = posDelta[atoms.z];
        }
        mixed4 pos3 = make_mixed4(0);
        mixed4 xpj3 = make_mixed4(0);
        if (atoms.w != -1) {
            pos3 = loadPos(oldPos, posqCorrection, atoms.w);
            xpj3 = posDelta[atoms.w];
        }
#if defined(__CUDACC__) && !defined(USE_DOUBLE_PRECISION)
        if (tol >= (mixed)9.9e-7) {
            float3 rij1 = make_float3((float)(pos.x - pos1.x), (float)(pos.y - pos1.y), (float)(pos.z - pos1.z));
            float3 rij2 = (atoms.z != -1) ? make_float3((float)(pos.x - pos2.x), (float)(pos.y - pos2.y), (float)(pos.z - pos2.z)) : make_float3(0.0f, 0.0f, 0.0f);
            float3 rij3 = (atoms.w != -1) ? make_float3((float)(pos.x - pos3.x), (float)(pos.y - pos3.y), (float)(pos.z - pos3.z)) : make_float3(0.0f, 0.0f, 0.0f);
            float fac1 = -2.0f * avgMass * __frcp_rn(rij1.x*rij1.x + rij1.y*rij1.y + rij1.z*rij1.z);
            float fac2 = (atoms.z != -1) ? (-2.0f * avgMass * __frcp_rn(rij2.x*rij2.x + rij2.y*rij2.y + rij2.z*rij2.z)) : 0.0f;
            float fac3 = (atoms.w != -1) ? (-2.0f * avgMass * __frcp_rn(rij3.x*rij3.x + rij3.y*rij3.y + rij3.z*rij3.z)) : 0.0f;
            float ftol = (float)tol;
            float3 vi = make_float3((float)xpi.x, (float)xpi.y, (float)xpi.z);
            float3 v1 = make_float3((float)xpj1.x, (float)xpj1.y, (float)xpj1.z);
            float3 v2 = make_float3((float)xpj2.x, (float)xpj2.y, (float)xpj2.z);
            float3 v3 = make_float3((float)xpj3.x, (float)xpj3.y, (float)xpj3.z);
            bool converged = false;
            int iteration = 0;
            while (iteration < 15 && !converged) {
                converged = true;
                float rrpr = (vi.x - v1.x)*rij1.x + (vi.y - v1.y)*rij1.y + (vi.z - v1.z)*rij1.z;
                float delta = fac1 * rrpr;
                vi.x += rij1.x*delta*invMassCentral; vi.y += rij1.y*delta*invMassCentral; vi.z += rij1.z*delta*invMassCentral;
                v1.x -= rij1.x*delta*invMassPeripheral; v1.y -= rij1.y*delta*invMassPeripheral; v1.z -= rij1.z*delta*invMassPeripheral;
                if (fabsf(delta) > ftol) converged = false;
                if (atoms.z != -1) {
                    rrpr = (vi.x - v2.x)*rij2.x + (vi.y - v2.y)*rij2.y + (vi.z - v2.z)*rij2.z;
                    delta = fac2 * rrpr;
                    vi.x += rij2.x*delta*invMassCentral; vi.y += rij2.y*delta*invMassCentral; vi.z += rij2.z*delta*invMassCentral;
                    v2.x -= rij2.x*delta*invMassPeripheral; v2.y -= rij2.y*delta*invMassPeripheral; v2.z -= rij2.z*delta*invMassPeripheral;
                    if (fabsf(delta) > ftol) converged = false;
                }
                if (atoms.w != -1) {
                    rrpr = (vi.x - v3.x)*rij3.x + (vi.y - v3.y)*rij3.y + (vi.z - v3.z)*rij3.z;
                    delta = fac3 * rrpr;
                    vi.x += rij3.x*delta*invMassCentral; vi.y += rij3.y*delta*invMassCentral; vi.z += rij3.z*delta*invMassCentral;
                    v3.x -= rij3.x*delta*invMassPeripheral; v3.y -= rij3.y*delta*invMassPeripheral; v3.z -= rij3.z*delta*invMassPeripheral;
                    if (fabsf(delta) > ftol) converged = false;
                }
                iteration++;
            }
            posDelta[atoms.x] = make_mixed4((mixed)vi.x, (mixed)vi.y, (mixed)vi.z, xpi.w);
            posDelta[atoms.y] = make_mixed4((mixed)v1.x, (mixed)v1.y, (mixed)v1.z, xpj1.w);
            if (atoms.z != -1)
                posDelta[atoms.z] = make_mixed4((mixed)v2.x, (mixed)v2.y, (mixed)v2.z, xpj2.w);
            if (atoms.w != -1)
                posDelta[atoms.w] = make_mixed4((mixed)v3.x, (mixed)v3.y, (mixed)v3.z, xpj3.w);
            index += GLOBAL_SIZE;
            continue;
        }
#endif

        // Precompute quantities.

        mixed3 rij1 = make_mixed3(pos.x-pos1.x, pos.y-pos1.y, pos.z-pos1.z);
        mixed3 rij2 = make_mixed3(pos.x-pos2.x, pos.y-pos2.y, pos.z-pos2.z);
        mixed3 rij3 = make_mixed3(pos.x-pos3.x, pos.y-pos3.y, pos.z-pos3.z);
        mixed rij1sq = rij1.x*rij1.x + rij1.y*rij1.y + rij1.z*rij1.z;
        mixed rij2sq = rij2.x*rij2.x + rij2.y*rij2.y + rij2.z*rij2.z;
        mixed rij3sq = rij3.x*rij3.x + rij3.y*rij3.y + rij3.z*rij3.z;

        // Iterate until convergence.

        mixed fac1 = -2.0 * avgMass * fastRcpM(rij1sq);
        mixed fac2 = (atoms.z != -1) ? (-2.0 * avgMass * fastRcpM(rij2sq)) : 0;
        mixed fac3 = (atoms.w != -1) ? (-2.0 * avgMass * fastRcpM(rij3sq)) : 0;
        bool converged = false;
        int iteration = 0;
        while (iteration < 15 && !converged) {
            converged = true;
            mixed3 rpij = make_mixed3(xpi.x-xpj1.x, xpi.y-xpj1.y, xpi.z-xpj1.z);
            mixed rrpr = rpij.x*rij1.x + rpij.y*rij1.y + rpij.z*rij1.z;
            mixed delta = fac1*rrpr;
            mixed3 dr = rij1*delta;
            xpi.x += dr.x*invMassCentral;
            xpi.y += dr.y*invMassCentral;
            xpi.z += dr.z*invMassCentral;
            xpj1.x -= dr.x*invMassPeripheral;
            xpj1.y -= dr.y*invMassPeripheral;
            xpj1.z -= dr.z*invMassPeripheral;
            if (fabs(delta) > tol)
                converged = false;
            if (atoms.z != -1) {
                rpij = make_mixed3(xpi.x-xpj2.x, xpi.y-xpj2.y, xpi.z-xpj2.z);
                rrpr = rpij.x*rij2.x + rpij.y*rij2.y + rpij.z*rij2.z;
                delta = fac2*rrpr;
                dr = rij2*delta;
                xpi.x += dr.x*invMassCentral;
                xpi.y += dr.y*invMassCentral;
                xpi.z += dr.z*invMassCentral;
                xpj2.x -= dr.x*invMassPeripheral;
                xpj2.y -= dr.y*invMassPeripheral;
                xpj2.z -= dr.z*invMassPeripheral;
                if (fabs(delta) > tol)
                    converged = false;
            }
            if (atoms.w != -1) {
                rpij = make_mixed3(xpi.x-xpj3.x, xpi.y-xpj3.y, xpi.z-xpj3.z);
                rrpr = rpij.x*rij3.x + rpij.y*rij3.y + rpij.z*rij3.z;
                delta = fac3*rrpr;
                dr = rij3*delta;
                xpi.x += dr.x*invMassCentral;
                xpi.y += dr.y*invMassCentral;
                xpi.z += dr.z*invMassCentral;
                xpj3.x -= dr.x*invMassPeripheral;
                xpj3.y -= dr.y*invMassPeripheral;
                xpj3.z -= dr.z*invMassPeripheral;
                if (fabs(delta) > tol)
                    converged = false;
            }
            iteration++;
        }

        // Record the new positions.

        posDelta[atoms.x] = xpi;
        posDelta[atoms.y] = xpj1;
        if (atoms.z != -1)
            posDelta[atoms.z] = xpj2;
        if (atoms.w != -1)
            posDelta[atoms.w] = xpj3;
        index += GLOBAL_SIZE;
    }
}

/**
 * Enforce constraints on SETTLE clusters
 */
KERNEL void applySettleToPositions(int numClusters, mixed tol, GLOBAL const real4* RESTRICT oldPos,
        GLOBAL mixed4* RESTRICT posDelta, GLOBAL const mixed4* RESTRICT velm, GLOBAL const int4* RESTRICT clusterAtoms,
        GLOBAL const float2* RESTRICT clusterParams
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifndef USE_MIXED_PRECISION
        GLOBAL real4* posqCorrection = 0;
#endif
    int index = GLOBAL_ID;
    while (index < numClusters) {
        // Load the data for this cluster.

        int4 atoms = clusterAtoms[index];
        float2 params = clusterParams[index];
        mixed4 apos0 = loadPos(oldPos, posqCorrection, atoms.x);
        mixed4 xp0 = posDelta[atoms.x];
        mixed4 apos1 = loadPos(oldPos, posqCorrection, atoms.y);
        mixed4 xp1 = posDelta[atoms.y];
        mixed4 apos2 = loadPos(oldPos, posqCorrection, atoms.z);
        mixed4 xp2 = posDelta[atoms.z];
#if defined(__CUDACC__) && !defined(USE_DOUBLE_PRECISION)
        if (tol >= (mixed)9.9e-7) {
            float m0 = __frcp_rn((float)velm[atoms.x].w);
            float m1 = __frcp_rn((float)velm[atoms.y].w);
            float m2 = __frcp_rn((float)velm[atoms.z].w);
            float xb0 = (float)(apos1.x - apos0.x), yb0 = (float)(apos1.y - apos0.y), zb0 = (float)(apos1.z - apos0.z);
            float xc0 = (float)(apos2.x - apos0.x), yc0 = (float)(apos2.y - apos0.y), zc0 = (float)(apos2.z - apos0.z);
            float x0 = (float)xp0.x, y0 = (float)xp0.y, z0 = (float)xp0.z;
            float x1 = (float)xp1.x, y1 = (float)xp1.y, z1 = (float)xp1.z;
            float x2 = (float)xp2.x, y2 = (float)xp2.y, z2 = (float)xp2.z;
            float invTotalMass = __frcp_rn(m0 + m1 + m2);
            float xcom = (x0*m0 + (xb0 + x1)*m1 + (xc0 + x2)*m2) * invTotalMass;
            float ycom = (y0*m0 + (yb0 + y1)*m1 + (yc0 + y2)*m2) * invTotalMass;
            float zcom = (z0*m0 + (zb0 + z1)*m1 + (zc0 + z2)*m2) * invTotalMass;
            float xa1 = x0 - xcom, ya1 = y0 - ycom, za1 = z0 - zcom;
            float xb1 = xb0 + x1 - xcom, yb1 = yb0 + y1 - ycom, zb1 = zb0 + z1 - zcom;
            float xc1 = xc0 + x2 - xcom, yc1 = yc0 + y2 - ycom, zc1 = zc0 + z2 - zcom;
            float xaksZd = yb0*zc0 - zb0*yc0, yaksZd = zb0*xc0 - xb0*zc0, zaksZd = xb0*yc0 - yb0*xc0;
            float xaksXd = ya1*zaksZd - za1*yaksZd, yaksXd = za1*xaksZd - xa1*zaksZd, zaksXd = xa1*yaksZd - ya1*xaksZd;
            float xaksYd = yaksZd*zaksXd - zaksZd*yaksXd, yaksYd = zaksZd*xaksXd - xaksZd*zaksXd, zaksYd = xaksZd*yaksXd - yaksZd*xaksXd;
            float invAxlng = rsqrtf(xaksXd*xaksXd + yaksXd*yaksXd + zaksXd*zaksXd);
            float invAylng = rsqrtf(xaksYd*xaksYd + yaksYd*yaksYd + zaksYd*zaksYd);
            float invAzlng = rsqrtf(xaksZd*xaksZd + yaksZd*yaksZd + zaksZd*zaksZd);
            float trns11 = xaksXd*invAxlng, trns21 = yaksXd*invAxlng, trns31 = zaksXd*invAxlng;
            float trns12 = xaksYd*invAylng, trns22 = yaksYd*invAylng, trns32 = zaksYd*invAylng;
            float trns13 = xaksZd*invAzlng, trns23 = yaksZd*invAzlng, trns33 = zaksZd*invAzlng;
            float xb0d = trns11*xb0 + trns21*yb0 + trns31*zb0;
            float yb0d = trns12*xb0 + trns22*yb0 + trns32*zb0;
            float xc0d = trns11*xc0 + trns21*yc0 + trns31*zc0;
            float yc0d = trns12*xc0 + trns22*yc0 + trns32*zc0;
            float za1d = trns13*xa1 + trns23*ya1 + trns33*za1;
            float xb1d = trns11*xb1 + trns21*yb1 + trns31*zb1;
            float yb1d = trns12*xb1 + trns22*yb1 + trns32*zb1;
            float zb1d = trns13*xb1 + trns23*yb1 + trns33*zb1;
            float xc1d = trns11*xc1 + trns21*yc1 + trns31*zc1;
            float yc1d = trns12*xc1 + trns22*yc1 + trns32*zc1;
            float zc1d = trns13*xc1 + trns23*yc1 + trns33*zc1;
            float rc = 0.5f * params.y;
            float rb = sqrtf(params.x*params.x - rc*rc);
            float ra = rb * (m1 + m2) * invTotalMass;
            rb -= ra;
            float sinphi = za1d * __frcp_rn(ra);
            float cosphi = sqrtf(1.0f - sinphi*sinphi);
            float sinpsi = (zb1d - zc1d) * __frcp_rn(2.0f * rc * cosphi);
            float cospsi = sqrtf(1.0f - sinpsi*sinpsi);
            float ya2d = ra * cosphi;
            float xb2d = -rc * cospsi;
            float yb2d = -rb * cosphi - rc * sinpsi * sinphi;
            float yc2d = -rb * cosphi + rc * sinpsi * sinphi;
            float xb2d2 = xb2d * xb2d;
            float hh2 = 4.0f*xb2d2 + (yb2d - yc2d)*(yb2d - yc2d) + (zb1d - zc1d)*(zb1d - zc1d);
            float deltx = 2.0f*xb2d + sqrtf(4.0f*xb2d2 - hh2 + params.y*params.y);
            xb2d -= deltx * 0.5f;
            float alpha = xb2d*(xb0d - xc0d) + yb0d*yb2d + yc0d*yc2d;
            float beta = xb2d*(yc0d - yb0d) + xb0d*yb2d + xc0d*yc2d;
            float gamma = xb0d*yb1d - xb1d*yb0d + xc0d*yc1d - xc1d*yc0d;
            float al2be2 = alpha*alpha + beta*beta;
            float sintheta = (alpha*gamma - beta*sqrtf(al2be2 - gamma*gamma)) * __frcp_rn(al2be2);
            float costheta = sqrtf(1.0f - sintheta*sintheta);
            float xa3d = -ya2d*sintheta, ya3d = ya2d*costheta, za3d = za1d;
            float xb3d = xb2d*costheta - yb2d*sintheta, yb3d = xb2d*sintheta + yb2d*costheta, zb3d = zb1d;
            float xc3d = -xb2d*costheta - yc2d*sintheta, yc3d = -xb2d*sintheta + yc2d*costheta, zc3d = zc1d;
            xp0.x = (mixed)(xcom + trns11*xa3d + trns12*ya3d + trns13*za3d);
            xp0.y = (mixed)(ycom + trns21*xa3d + trns22*ya3d + trns23*za3d);
            xp0.z = (mixed)(zcom + trns31*xa3d + trns32*ya3d + trns33*za3d);
            xp1.x = (mixed)(xcom + trns11*xb3d + trns12*yb3d + trns13*zb3d - xb0);
            xp1.y = (mixed)(ycom + trns21*xb3d + trns22*yb3d + trns23*zb3d - yb0);
            xp1.z = (mixed)(zcom + trns31*xb3d + trns32*yb3d + trns33*zb3d - zb0);
            xp2.x = (mixed)(xcom + trns11*xc3d + trns12*yc3d + trns13*zc3d - xc0);
            xp2.y = (mixed)(ycom + trns21*xc3d + trns22*yc3d + trns23*zc3d - yc0);
            xp2.z = (mixed)(zcom + trns31*xc3d + trns32*yc3d + trns33*zc3d - zc0);
            posDelta[atoms.x] = xp0;
            posDelta[atoms.y] = xp1;
            posDelta[atoms.z] = xp2;
            index += GLOBAL_SIZE;
            continue;
        }
#endif
        mixed m0 = fastRcpM(velm[atoms.x].w);
        mixed m1 = fastRcpM(velm[atoms.y].w);
        mixed m2 = fastRcpM(velm[atoms.z].w);

        // Apply the SETTLE algorithm.

        mixed xb0 = apos1.x-apos0.x;
        mixed yb0 = apos1.y-apos0.y;
        mixed zb0 = apos1.z-apos0.z;
        mixed xc0 = apos2.x-apos0.x;
        mixed yc0 = apos2.y-apos0.y;
        mixed zc0 = apos2.z-apos0.z;

        mixed invTotalMass = fastRcpM(m0+m1+m2);
        mixed xcom = (xp0.x*m0 + (xb0+xp1.x)*m1 + (xc0+xp2.x)*m2) * invTotalMass;
        mixed ycom = (xp0.y*m0 + (yb0+xp1.y)*m1 + (yc0+xp2.y)*m2) * invTotalMass;
        mixed zcom = (xp0.z*m0 + (zb0+xp1.z)*m1 + (zc0+xp2.z)*m2) * invTotalMass;

        mixed xa1 = xp0.x - xcom;
        mixed ya1 = xp0.y - ycom;
        mixed za1 = xp0.z - zcom;
        mixed xb1 = xb0 + xp1.x - xcom;
        mixed yb1 = yb0 + xp1.y - ycom;
        mixed zb1 = zb0 + xp1.z - zcom;
        mixed xc1 = xc0 + xp2.x - xcom;
        mixed yc1 = yc0 + xp2.y - ycom;
        mixed zc1 = zc0 + xp2.z - zcom;

        mixed xaksZd = yb0*zc0 - zb0*yc0;
        mixed yaksZd = zb0*xc0 - xb0*zc0;
        mixed zaksZd = xb0*yc0 - yb0*xc0;
        mixed xaksXd = ya1*zaksZd - za1*yaksZd;
        mixed yaksXd = za1*xaksZd - xa1*zaksZd;
        mixed zaksXd = xa1*yaksZd - ya1*xaksZd;
        mixed xaksYd = yaksZd*zaksXd - zaksZd*yaksXd;
        mixed yaksYd = zaksZd*xaksXd - xaksZd*zaksXd;
        mixed zaksYd = xaksZd*yaksXd - yaksZd*xaksXd;

        mixed invAxlng = fastRsqrtM(xaksXd*xaksXd + yaksXd*yaksXd + zaksXd*zaksXd);
        mixed invAylng = fastRsqrtM(xaksYd*xaksYd + yaksYd*yaksYd + zaksYd*zaksYd);
        mixed invAzlng = fastRsqrtM(xaksZd*xaksZd + yaksZd*yaksZd + zaksZd*zaksZd);
        mixed trns11 = xaksXd * invAxlng;
        mixed trns21 = yaksXd * invAxlng;
        mixed trns31 = zaksXd * invAxlng;
        mixed trns12 = xaksYd * invAylng;
        mixed trns22 = yaksYd * invAylng;
        mixed trns32 = zaksYd * invAylng;
        mixed trns13 = xaksZd * invAzlng;
        mixed trns23 = yaksZd * invAzlng;
        mixed trns33 = zaksZd * invAzlng;

        mixed xb0d = trns11*xb0 + trns21*yb0 + trns31*zb0;
        mixed yb0d = trns12*xb0 + trns22*yb0 + trns32*zb0;
        mixed xc0d = trns11*xc0 + trns21*yc0 + trns31*zc0;
        mixed yc0d = trns12*xc0 + trns22*yc0 + trns32*zc0;
        mixed za1d = trns13*xa1 + trns23*ya1 + trns33*za1;
        mixed xb1d = trns11*xb1 + trns21*yb1 + trns31*zb1;
        mixed yb1d = trns12*xb1 + trns22*yb1 + trns32*zb1;
        mixed zb1d = trns13*xb1 + trns23*yb1 + trns33*zb1;
        mixed xc1d = trns11*xc1 + trns21*yc1 + trns31*zc1;
        mixed yc1d = trns12*xc1 + trns22*yc1 + trns32*zc1;
        mixed zc1d = trns13*xc1 + trns23*yc1 + trns33*zc1;

        //                                        --- Step2  A2' ---

        float rc = 0.5f*params.y;
        mixed rb = fastSqrtM(params.x*params.x-rc*rc);
        mixed ra = rb*(m1+m2)*invTotalMass;
        rb -= ra;
        mixed sinphi = za1d*fastRcpM(ra);
        mixed cosphi = fastSqrtM(1-sinphi*sinphi);
        mixed sinpsi = (zb1d-zc1d) * fastRcpM(2*rc*cosphi);
        mixed cospsi = fastSqrtM(1-sinpsi*sinpsi);

        mixed ya2d =   ra*cosphi;
        mixed xb2d = - rc*cospsi;
        mixed yb2d = - rb*cosphi - rc*sinpsi*sinphi;
        mixed yc2d = - rb*cosphi + rc*sinpsi*sinphi;
        mixed xb2d2 = xb2d*xb2d;
        mixed hh2 = 4.0f*xb2d2 + (yb2d-yc2d)*(yb2d-yc2d) + (zb1d-zc1d)*(zb1d-zc1d);
        mixed deltx = 2.0f*xb2d + fastSqrtM(4.0f*xb2d2 - hh2 + params.y*params.y);
        xb2d -= deltx*0.5f;

        //                                        --- Step3  al,be,ga ---

        mixed alpha = (xb2d*(xb0d-xc0d) + yb0d*yb2d + yc0d*yc2d);
        mixed beta = (xb2d*(yc0d-yb0d) + xb0d*yb2d + xc0d*yc2d);
        mixed gamma = xb0d*yb1d - xb1d*yb0d + xc0d*yc1d - xc1d*yc0d;

        mixed al2be2 = alpha*alpha + beta*beta;
        mixed sintheta = (alpha*gamma - beta*fastSqrtM(al2be2 - gamma*gamma)) * fastRcpM(al2be2);

        //                                        --- Step4  A3' ---

        mixed costheta = fastSqrtM(1-sintheta*sintheta);
        mixed xa3d = - ya2d*sintheta;
        mixed ya3d =   ya2d*costheta;
        mixed za3d = za1d;
        mixed xb3d =   xb2d*costheta - yb2d*sintheta;
        mixed yb3d =   xb2d*sintheta + yb2d*costheta;
        mixed zb3d = zb1d;
        mixed xc3d = - xb2d*costheta - yc2d*sintheta;
        mixed yc3d = - xb2d*sintheta + yc2d*costheta;
        mixed zc3d = zc1d;

        //                                        --- Step5  A3 ---

        mixed xa3 = trns11*xa3d + trns12*ya3d + trns13*za3d;
        mixed ya3 = trns21*xa3d + trns22*ya3d + trns23*za3d;
        mixed za3 = trns31*xa3d + trns32*ya3d + trns33*za3d;
        mixed xb3 = trns11*xb3d + trns12*yb3d + trns13*zb3d;
        mixed yb3 = trns21*xb3d + trns22*yb3d + trns23*zb3d;
        mixed zb3 = trns31*xb3d + trns32*yb3d + trns33*zb3d;
        mixed xc3 = trns11*xc3d + trns12*yc3d + trns13*zc3d;
        mixed yc3 = trns21*xc3d + trns22*yc3d + trns23*zc3d;
        mixed zc3 = trns31*xc3d + trns32*yc3d + trns33*zc3d;

        xp0.x = xcom + xa3;
        xp0.y = ycom + ya3;
        xp0.z = zcom + za3;
        xp1.x = xcom + xb3 - xb0;
        xp1.y = ycom + yb3 - yb0;
        xp1.z = zcom + zb3 - zb0;
        xp2.x = xcom + xc3 - xc0;
        xp2.y = ycom + yc3 - yc0;
        xp2.z = zcom + zc3 - zc0;

        // Record the new positions.

        posDelta[atoms.x] = xp0;
        posDelta[atoms.y] = xp1;
        posDelta[atoms.z] = xp2;
        index += GLOBAL_SIZE;
    }
}

/**
 * Enforce velocity constraints on SETTLE clusters
 */
KERNEL void applySettleToVelocities(int numClusters, mixed tol, GLOBAL const real4* RESTRICT oldPos,
        GLOBAL mixed4* RESTRICT posDelta, GLOBAL mixed4* RESTRICT velm, GLOBAL const int4* RESTRICT clusterAtoms,
        GLOBAL const float2* RESTRICT clusterParams
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifndef USE_MIXED_PRECISION
        GLOBAL real4* posqCorrection = 0;
#endif
    for (int index = GLOBAL_ID; index < numClusters; index += GLOBAL_SIZE) {
        // Load the data for this cluster.

        int4 atoms = clusterAtoms[index];
        mixed4 apos0 = loadPos(oldPos, posqCorrection, atoms.x);
        mixed4 apos1 = loadPos(oldPos, posqCorrection, atoms.y);
        mixed4 apos2 = loadPos(oldPos, posqCorrection, atoms.z);
        mixed4 v0 = velm[atoms.x];
        mixed4 v1 = velm[atoms.y];
        mixed4 v2 = velm[atoms.z];
#if defined(__CUDACC__) && !defined(USE_DOUBLE_PRECISION)
        if (tol >= (mixed)9.9e-7) {
            float invM0 = (float)v0.w, invM1 = (float)v1.w, invM2 = (float)v2.w;
            float mA = __frcp_rn(invM0), mB = __frcp_rn(invM1), mC = __frcp_rn(invM2);
            float3 eAB = make_float3((float)(apos1.x - apos0.x), (float)(apos1.y - apos0.y), (float)(apos1.z - apos0.z));
            float3 eBC = make_float3((float)(apos2.x - apos1.x), (float)(apos2.y - apos1.y), (float)(apos2.z - apos1.z));
            float3 eCA = make_float3((float)(apos0.x - apos2.x), (float)(apos0.y - apos2.y), (float)(apos0.z - apos2.z));
            eAB *= rsqrtf(eAB.x*eAB.x + eAB.y*eAB.y + eAB.z*eAB.z);
            eBC *= rsqrtf(eBC.x*eBC.x + eBC.y*eBC.y + eBC.z*eBC.z);
            eCA *= rsqrtf(eCA.x*eCA.x + eCA.y*eCA.y + eCA.z*eCA.z);
            float v0x = (float)v0.x, v0y = (float)v0.y, v0z = (float)v0.z;
            float v1x = (float)v1.x, v1y = (float)v1.y, v1z = (float)v1.z;
            float v2x = (float)v2.x, v2y = (float)v2.y, v2z = (float)v2.z;
            float vAB = (v1x - v0x)*eAB.x + (v1y - v0y)*eAB.y + (v1z - v0z)*eAB.z;
            float vBC = (v2x - v1x)*eBC.x + (v2y - v1y)*eBC.y + (v2z - v1z)*eBC.z;
            float vCA = (v0x - v2x)*eCA.x + (v0y - v2y)*eCA.y + (v0z - v2z)*eCA.z;
            float cA = -(eAB.x*eCA.x + eAB.y*eCA.y + eAB.z*eCA.z);
            float cB = -(eAB.x*eBC.x + eAB.y*eBC.y + eAB.z*eBC.z);
            float cC = -(eBC.x*eCA.x + eBC.y*eCA.y + eBC.z*eCA.z);
            float s2A = 1.0f - cA*cA, s2B = 1.0f - cB*cB, s2C = 1.0f - cC*cC;
            float mABCinv = __frcp_rn(mA * mB * mC);
            float denom = (((s2A*mB + s2B*mA)*mC + (s2A*mB*mB + 2.0f*(cA*cB*cC + 1.0f)*mA*mB + s2B*mA*mA))*mC + s2C*mA*mB*(mA + mB))*mABCinv;
            float invDenom = __frcp_rn(denom);
            float mSum = mA + mB + mC;
            float tab = ((cB*cC*mA - cA*mB - cA*mC)*vCA + (cA*cC*mB - cB*mC - cB*mA)*vBC + (s2C*mA*mA*mB*mB*mABCinv + mSum)*vAB)*invDenom;
            float tbc = ((cA*cB*mC - cC*mB - cC*mA)*vCA + (s2A*mB*mB*mC*mC*mABCinv + mSum)*vBC + (cA*cC*mB - cB*mA - cB*mC)*vAB)*invDenom;
            float tca = ((s2B*mA*mA*mC*mC*mABCinv + mSum)*vCA + (cA*cB*mC - cC*mB - cC*mA)*vBC + (cB*cC*mA - cA*mB - cA*mC)*vAB)*invDenom;
            v0.x = (mixed)(v0x + (tab*eAB.x - tca*eCA.x)*invM0);
            v0.y = (mixed)(v0y + (tab*eAB.y - tca*eCA.y)*invM0);
            v0.z = (mixed)(v0z + (tab*eAB.z - tca*eCA.z)*invM0);
            v1.x = (mixed)(v1x + (tbc*eBC.x - tab*eAB.x)*invM1);
            v1.y = (mixed)(v1y + (tbc*eBC.y - tab*eAB.y)*invM1);
            v1.z = (mixed)(v1z + (tbc*eBC.z - tab*eAB.z)*invM1);
            v2.x = (mixed)(v2x + (tca*eCA.x - tbc*eBC.x)*invM2);
            v2.y = (mixed)(v2y + (tca*eCA.y - tbc*eBC.y)*invM2);
            v2.z = (mixed)(v2z + (tca*eCA.z - tbc*eBC.z)*invM2);
            velm[atoms.x] = v0;
            velm[atoms.y] = v1;
            velm[atoms.z] = v2;
            continue;
        }
#endif
        
        // Compute intermediate quantities: the atom masses, the bond directions, the relative velocities,
        // and the angle cosines and sines.
        
        mixed mA = fastRcpM(v0.w);
        mixed mB = fastRcpM(v1.w);
        mixed mC = fastRcpM(v2.w);
        mixed3 eAB = make_mixed3(apos1.x-apos0.x, apos1.y-apos0.y, apos1.z-apos0.z);
        mixed3 eBC = make_mixed3(apos2.x-apos1.x, apos2.y-apos1.y, apos2.z-apos1.z);
        mixed3 eCA = make_mixed3(apos0.x-apos2.x, apos0.y-apos2.y, apos0.z-apos2.z);
        eAB *= fastRsqrtM(eAB.x*eAB.x + eAB.y*eAB.y + eAB.z*eAB.z);
        eBC *= fastRsqrtM(eBC.x*eBC.x + eBC.y*eBC.y + eBC.z*eBC.z);
        eCA *= fastRsqrtM(eCA.x*eCA.x + eCA.y*eCA.y + eCA.z*eCA.z);
        mixed vAB = (v1.x-v0.x)*eAB.x + (v1.y-v0.y)*eAB.y + (v1.z-v0.z)*eAB.z;
        mixed vBC = (v2.x-v1.x)*eBC.x + (v2.y-v1.y)*eBC.y + (v2.z-v1.z)*eBC.z;
        mixed vCA = (v0.x-v2.x)*eCA.x + (v0.y-v2.y)*eCA.y + (v0.z-v2.z)*eCA.z;
        mixed cA = -(eAB.x*eCA.x + eAB.y*eCA.y + eAB.z*eCA.z);
        mixed cB = -(eAB.x*eBC.x + eAB.y*eBC.y + eAB.z*eBC.z);
        mixed cC = -(eBC.x*eCA.x + eBC.y*eCA.y + eBC.z*eCA.z);
        mixed s2A = 1-cA*cA;
        mixed s2B = 1-cB*cB;
        mixed s2C = 1-cC*cC;
        
        // Solve the equations.  These are different from those in the SETTLE paper (JCC 13(8), pp. 952-962, 1992), because
        // in going from equations B1 to B2, they make the assumption that mB=mC (but don't bother to mention they're
        // making that assumption).  We allow all three atoms to have different masses.
        
        mixed mABCinv = fastRcpM(mA*mB*mC);
        mixed denom = (((s2A*mB+s2B*mA)*mC+(s2A*mB*mB+2*(cA*cB*cC+1)*mA*mB+s2B*mA*mA))*mC+s2C*mA*mB*(mA+mB))*mABCinv;
        mixed invDenom = fastRcpM(denom);
        mixed mSum = mA+mB+mC;
        mixed tab = ((cB*cC*mA-cA*mB-cA*mC)*vCA + (cA*cC*mB-cB*mC-cB*mA)*vBC + (s2C*mA*mA*mB*mB*mABCinv+mSum)*vAB)*invDenom;
        mixed tbc = ((cA*cB*mC-cC*mB-cC*mA)*vCA + (s2A*mB*mB*mC*mC*mABCinv+mSum)*vBC + (cA*cC*mB-cB*mA-cB*mC)*vAB)*invDenom;
        mixed tca = ((s2B*mA*mA*mC*mC*mABCinv+mSum)*vCA + (cA*cB*mC-cC*mB-cC*mA)*vBC + (cB*cC*mA-cA*mB-cA*mC)*vAB)*invDenom;
        v0.x += (tab*eAB.x - tca*eCA.x)*v0.w;
        v0.y += (tab*eAB.y - tca*eCA.y)*v0.w;
        v0.z += (tab*eAB.z - tca*eCA.z)*v0.w;
        v1.x += (tbc*eBC.x - tab*eAB.x)*v1.w;
        v1.y += (tbc*eBC.y - tab*eAB.y)*v1.w;
        v1.z += (tbc*eBC.z - tab*eAB.z)*v1.w;
        v2.x += (tca*eCA.x - tbc*eBC.x)*v2.w;
        v2.y += (tca*eCA.y - tbc*eBC.y)*v2.w;
        v2.z += (tca*eCA.z - tbc*eBC.z)*v2.w;
        velm[atoms.x] = v0;
        velm[atoms.y] = v1;
        velm[atoms.z] = v2;
    }
}

/**
 * Compute the direction each CCMA constraint is pointing in.  This is called once at the beginning of constraint evaluation.
 */
DEVICE void computeCCMAConstraintDirections(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL mixed4* RESTRICT constraintDistance,
        GLOBAL const real4* RESTRICT atomPositions
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifndef USE_MIXED_PRECISION
        GLOBAL real4* posqCorrection = 0;
#endif
    for (int index = GLOBAL_ID; index < NUM_CCMA_CONSTRAINTS; index += GLOBAL_SIZE) {
        // Compute the direction for this constraint.

        int2 atoms = constraintAtoms[index];
        mixed4 dir = constraintDistance[index];
        mixed4 oldPos1 = loadPos(atomPositions, posqCorrection, atoms.x);
        mixed4 oldPos2 = loadPos(atomPositions, posqCorrection, atoms.y);
        dir.x = oldPos1.x-oldPos2.x;
        dir.y = oldPos1.y-oldPos2.y;
        dir.z = oldPos1.z-oldPos2.z;
        constraintDistance[index] = dir;
    }
}

KERNEL void computeCCMAConstraintDirectionsKernel(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL mixed4* RESTRICT constraintDistance,
        GLOBAL const real4* RESTRICT atomPositions, GLOBAL int* RESTRICT converged
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#ifdef USE_MIXED_PRECISION
    computeCCMAConstraintDirections(constraintAtoms, constraintDistance, atomPositions, posqCorrection);
#else
    computeCCMAConstraintDirections(constraintAtoms, constraintDistance, atomPositions);
#endif
    if (GLOBAL_ID == 0) {
        converged[0] = 1;
        converged[1] = 0;
    }
}

/**
 * Compute the force applied by each CCMA position constraint.
 */
DEVICE void computeCCMAPositionConstraintForce(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL const mixed4* RESTRICT constraintDistance,
        GLOBAL const mixed4* RESTRICT atomPositions, GLOBAL const mixed* RESTRICT reducedMass, GLOBAL mixed* RESTRICT delta1,
        mixed tol, int iteration, LOCAL_ARG int* groupConverged) {
    if (LOCAL_ID == 0)
        *groupConverged = 1;
    SYNC_THREADS;
    mixed lowerTol = 1-2*tol+tol*tol;
    mixed upperTol = 1+2*tol+tol*tol;
    bool threadConverged = true;
    for (int index = GLOBAL_ID; index < NUM_CCMA_CONSTRAINTS; index += GLOBAL_SIZE) {
        // Compute the force due to this constraint.

        int2 atoms = constraintAtoms[index];
        mixed4 dir = constraintDistance[index];
        mixed4 rp_ij = atomPositions[atoms.x]-atomPositions[atoms.y];
        rp_ij.x += dir.x;
        rp_ij.y += dir.y;
        rp_ij.z += dir.z;
        mixed rrpr = rp_ij.x*dir.x + rp_ij.y*dir.y + rp_ij.z*dir.z;
        mixed d_ij2 = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z;
        mixed rp2 = rp_ij.x*rp_ij.x + rp_ij.y*rp_ij.y + rp_ij.z*rp_ij.z;
        mixed dist2 = dir.w*dir.w;
        mixed diff = dist2 - rp2;
        delta1[index] = (rrpr > d_ij2*1e-6f ? reducedMass[index]*diff/rrpr : 0.0f);
        threadConverged &= (rp2 > lowerTol*dist2 && rp2 < upperTol*dist2);
    }
    if (*groupConverged && !threadConverged)
        *groupConverged = 0;
}

KERNEL void computeCCMAPositionConstraintForceKernel(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL const mixed4* RESTRICT constraintDistance,
        GLOBAL const mixed4* RESTRICT atomPositions, GLOBAL const mixed* RESTRICT reducedMass, GLOBAL mixed* RESTRICT delta1,
        GLOBAL int* RESTRICT converged, GLOBAL int* RESTRICT hostConvergedFlag, mixed tol, int iteration) {
    LOCAL int groupConverged;
    if (converged[1-iteration%2]) {
        if (GLOBAL_ID == 0) {
            converged[iteration%2] = 1;
            hostConvergedFlag[0] = 1;
        }
        return; // The constraint iteration has already converged.
    }
    computeCCMAPositionConstraintForce(constraintAtoms, constraintDistance, atomPositions, reducedMass,
            delta1, tol, iteration, &groupConverged);
    SYNC_THREADS;
    if (LOCAL_ID == 0 && !groupConverged)
        converged[iteration%2] = 0;
}

/**
 * Compute the force applied by each CCMA velocity constraint.
 */
DEVICE void computeCCMAVelocityConstraintForce(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL const mixed4* RESTRICT constraintDistance,
        GLOBAL const mixed4* RESTRICT atomPositions, GLOBAL const mixed* RESTRICT reducedMass, GLOBAL mixed* RESTRICT delta1,
        mixed tol, int iteration, LOCAL_ARG int* groupConverged) {
    if (LOCAL_ID == 0)
        *groupConverged = 1;
    SYNC_THREADS;
    bool threadConverged = true;
    for (int index = GLOBAL_ID; index < NUM_CCMA_CONSTRAINTS; index += GLOBAL_SIZE) {
        // Compute the force due to this constraint.

        int2 atoms = constraintAtoms[index];
        mixed4 dir = constraintDistance[index];
        mixed4 rp_ij = atomPositions[atoms.x]-atomPositions[atoms.y];
        mixed rrpr = rp_ij.x*dir.x + rp_ij.y*dir.y + rp_ij.z*dir.z;
        mixed d_ij2 = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z;
        delta1[index] = -2*reducedMass[index]*rrpr/d_ij2;
        threadConverged &= (fabs(delta1[index]) <= tol);
    }
    if (*groupConverged && !threadConverged)
        *groupConverged = 0;
}

KERNEL void computeCCMAVelocityConstraintForceKernel(GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL const mixed4* RESTRICT constraintDistance,
        GLOBAL const mixed4* RESTRICT atomPositions, GLOBAL const mixed* RESTRICT reducedMass, GLOBAL mixed* RESTRICT delta1,
        GLOBAL int* RESTRICT converged, GLOBAL int* RESTRICT hostConvergedFlag, mixed tol, int iteration) {
    LOCAL int groupConverged;
    if (converged[1-iteration%2]) {
        if (GROUP_ID == 0 && LOCAL_ID == 0) {
            converged[iteration%2] = 1;
            hostConvergedFlag[0] = 1;
        }
        return; // The constraint iteration has already converged.
    }
    computeCCMAVelocityConstraintForce(constraintAtoms, constraintDistance, atomPositions, reducedMass,
            delta1, tol, iteration, &groupConverged);
    if (LOCAL_ID == 0 && !groupConverged)
        converged[iteration%2] = 0;
}

/**
 * Multiply the vector of CCMA constraint forces by the constraint matrix.
 */
DEVICE void multiplyByCCMAConstraintMatrix(GLOBAL const mixed* RESTRICT delta1, GLOBAL mixed* RESTRICT delta2, GLOBAL const int* RESTRICT constraintMatrixColumn,
        GLOBAL const mixed* RESTRICT constraintMatrixValue, int iteration) {
    // Multiply by the inverse constraint matrix.

    for (int index = GLOBAL_ID; index < NUM_CCMA_CONSTRAINTS; index += GLOBAL_SIZE) {
        mixed sum = 0;
        for (int i = 0; ; i++) {
            int element = index+i*NUM_CCMA_CONSTRAINTS;
            int column = constraintMatrixColumn[element];
            if (column >= NUM_CCMA_CONSTRAINTS)
                break;
            sum += delta1[column]*constraintMatrixValue[element];
        }
        delta2[index] = sum;
    }
}

KERNEL void multiplyByCCMAConstraintMatrixKernel(GLOBAL const mixed* RESTRICT delta1, GLOBAL mixed* RESTRICT delta2, GLOBAL const int* RESTRICT constraintMatrixColumn,
        GLOBAL const mixed* RESTRICT constraintMatrixValue, GLOBAL const int* RESTRICT converged, int iteration) {
    if (converged[iteration%2])
        return; // The constraint iteration has already converged.
    multiplyByCCMAConstraintMatrix(delta1, delta2, constraintMatrixColumn, constraintMatrixValue, iteration);
}

/**
 * Update the atom positions based on CCMA constraint forces.
 */
DEVICE void updateCCMAAtomPositions(GLOBAL const int* RESTRICT atoms, GLOBAL const int* RESTRICT numAtomConstraints, GLOBAL const int* RESTRICT atomConstraints,
        GLOBAL const mixed4* RESTRICT constraintDistance, GLOBAL mixed4* RESTRICT atomPositions, GLOBAL const mixed4* RESTRICT velm,
        GLOBAL const mixed* RESTRICT delta1, GLOBAL const mixed* RESTRICT delta2, int iteration) {
    mixed damping = (iteration < 2 ? 0.5f : 1.0f);
    for (int i = GLOBAL_ID; i < NUM_CCMA_ATOMS; i += GLOBAL_SIZE) {
        // Compute the new position of this atom.

        int index = atoms[i];
        mixed4 atomPos = atomPositions[index];
        mixed invMass = velm[index].w;
        int num = numAtomConstraints[index];
        for (int i = 0; i < num; i++) {
            int constraint = atomConstraints[index+i*NUM_ATOMS];
            bool forward = (constraint > 0);
            constraint = (forward ? constraint-1 : -constraint-1);
            mixed constraintForce = damping*invMass*delta2[constraint];
            constraintForce = (forward ? constraintForce : -constraintForce);
            mixed4 dir = constraintDistance[constraint];
            atomPos.x += constraintForce*dir.x;
            atomPos.y += constraintForce*dir.y;
            atomPos.z += constraintForce*dir.z;
        }
        atomPositions[index] = atomPos;
    }
}

KERNEL void updateCCMAAtomPositionsKernel(GLOBAL const int* RESTRICT atoms, GLOBAL const int* RESTRICT numAtomConstraints, GLOBAL const int* RESTRICT atomConstraints,
        GLOBAL const mixed4* RESTRICT constraintDistance, GLOBAL mixed4* RESTRICT atomPositions, GLOBAL const mixed4* RESTRICT velm,
        GLOBAL const mixed* RESTRICT delta1, GLOBAL const mixed* RESTRICT delta2, GLOBAL int* RESTRICT converged, int iteration) {
    if (GROUP_ID == 0 && LOCAL_ID == 0)
        converged[1-iteration%2] = 1;
    if (converged[iteration%2])
        return; // The constraint iteration has already converged.
    updateCCMAAtomPositions(atoms, numAtomConstraints, atomConstraints, constraintDistance, atomPositions, velm,
            delta1, delta2, iteration);
}

/**
 * Run the entire CCMA iteration within a single kernel.  This has far less overhead than
 * using multiple kernels, but requires the calculation to use only a single workgroup.
 * That makes it faster for small numbers of constraints, but slower for large numbers.
 */
KERNEL void runCCMA(int constrainVelocities, GLOBAL const int* RESTRICT atoms, GLOBAL const int* RESTRICT numAtomConstraints, GLOBAL const int* RESTRICT atomConstraints,
        GLOBAL const int2* RESTRICT constraintAtoms, GLOBAL mixed4* RESTRICT constraintDistance, GLOBAL const real4* RESTRICT atomPositions,
        GLOBAL mixed4* RESTRICT velm, GLOBAL mixed4* RESTRICT posDelta, GLOBAL const mixed* RESTRICT reducedMass,
        GLOBAL mixed* RESTRICT delta1, GLOBAL mixed* RESTRICT delta2, GLOBAL const int* RESTRICT constraintMatrixColumn,
        GLOBAL const mixed* RESTRICT constraintMatrixValue, mixed tol
#ifdef USE_MIXED_PRECISION
        , GLOBAL const real4* RESTRICT posqCorrection
#endif
        ) {
#if defined(__CUDACC__) && NUM_CCMA_CONSTRAINTS > 0 && NUM_CCMA_CONSTRAINTS <= 32 && NUM_CCMA_ATOMS > 0 && NUM_CCMA_ATOMS <= 64
#ifndef USE_MIXED_PRECISION
    GLOBAL const real4* posqCorrection = 0;
#endif
    const int lane = LOCAL_ID;
    if (lane >= 32)
        return;
    LOCAL int sAtomIdx[NUM_CCMA_ATOMS];
    LOCAL mixed4 sPos[NUM_CCMA_ATOMS];
    LOCAL mixed sInvMass[NUM_CCMA_ATOMS];
    LOCAL mixed4 sDir[NUM_CCMA_CONSTRAINTS];
    LOCAL mixed sRedMass[NUM_CCMA_CONSTRAINTS];
    LOCAL int2 sCAtomLocal[NUM_CCMA_CONSTRAINTS];
    LOCAL mixed sDelta1[NUM_CCMA_CONSTRAINTS];
    LOCAL mixed sDelta2[NUM_CCMA_CONSTRAINTS];
    GLOBAL mixed4* posArr = (constrainVelocities ? velm : posDelta);
    for (int i = lane; i < NUM_CCMA_ATOMS; i += 32) {
        int idx = atoms[i];
        sAtomIdx[i] = idx;
        sPos[i] = posArr[idx];
        sInvMass[i] = velm[idx].w;
    }
    __syncwarp();
    if (lane < NUM_CCMA_CONSTRAINTS) {
        int2 ca = constraintAtoms[lane];
        mixed4 dir = constraintDistance[lane];
        mixed4 oldPos1 = loadPos(atomPositions, posqCorrection, ca.x);
        mixed4 oldPos2 = loadPos(atomPositions, posqCorrection, ca.y);
        dir.x = oldPos1.x - oldPos2.x;
        dir.y = oldPos1.y - oldPos2.y;
        dir.z = oldPos1.z - oldPos2.z;
        sDir[lane] = dir;
        sRedMass[lane] = reducedMass[lane];
        int lx = 0, ly = 0;
        for (int i = 0; i < NUM_CCMA_ATOMS; i++) {
            int idx = sAtomIdx[i];
            if (idx == ca.x) lx = i;
            if (idx == ca.y) ly = i;
        }
        sCAtomLocal[lane] = make_int2(lx, ly);
    }
    __syncwarp();
    mixed lowerTol = 1 - 2*tol + tol*tol;
    mixed upperTol = 1 + 2*tol + tol*tol;
    for (int iteration = 0; iteration < 150; iteration++) {
        bool threadConverged = true;
        if (lane < NUM_CCMA_CONSTRAINTS) {
            int2 cl = sCAtomLocal[lane];
            mixed4 dir = sDir[lane];
            mixed4 rp_ij = sPos[cl.x] - sPos[cl.y];
            if (constrainVelocities) {
                mixed rrpr = rp_ij.x*dir.x + rp_ij.y*dir.y + rp_ij.z*dir.z;
                mixed d_ij2 = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z;
                mixed d1 = -2*sRedMass[lane]*rrpr/d_ij2;
                sDelta1[lane] = d1;
                threadConverged = (fabs(d1) <= tol);
            }
            else {
                rp_ij.x += dir.x;
                rp_ij.y += dir.y;
                rp_ij.z += dir.z;
                mixed rrpr = rp_ij.x*dir.x + rp_ij.y*dir.y + rp_ij.z*dir.z;
                mixed d_ij2 = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z;
                mixed rp2 = rp_ij.x*rp_ij.x + rp_ij.y*rp_ij.y + rp_ij.z*rp_ij.z;
                mixed dist2 = dir.w*dir.w;
                mixed diff = dist2 - rp2;
                sDelta1[lane] = (rrpr > d_ij2*(mixed)1e-6f ? sRedMass[lane]*diff/rrpr : (mixed)0.0f);
                threadConverged = (rp2 > lowerTol*dist2 && rp2 < upperTol*dist2);
            }
        }
        bool allConv = (__all_sync(0xffffffff, threadConverged) != 0);
        if (lane < NUM_CCMA_CONSTRAINTS) {
            mixed sum = 0;
            for (int k = 0; ; k++) {
                int el = lane + k*NUM_CCMA_CONSTRAINTS;
                int col = constraintMatrixColumn[el];
                if (col >= NUM_CCMA_CONSTRAINTS)
                    break;
                sum += sDelta1[col]*constraintMatrixValue[el];
            }
            sDelta2[lane] = sum;
        }
        __syncwarp();
        mixed damping = (iteration < 2 ? (mixed)0.5f : (mixed)1.0f);
        for (int i = lane; i < NUM_CCMA_ATOMS; i += 32) {
            int idx = sAtomIdx[i];
            mixed4 ap = sPos[i];
            mixed invM = sInvMass[i];
            int num = numAtomConstraints[idx];
            for (int k = 0; k < num; k++) {
                int c = atomConstraints[idx + k*NUM_ATOMS];
                bool fwd = (c > 0);
                c = (fwd ? c - 1 : -c - 1);
                mixed cf = damping * invM * sDelta2[c];
                cf = (fwd ? cf : -cf);
                mixed4 d = sDir[c];
                ap.x += cf*d.x;
                ap.y += cf*d.y;
                ap.z += cf*d.z;
            }
            sPos[i] = ap;
        }
        __syncwarp();
        if (allConv)
            break;
    }
    for (int i = lane; i < NUM_CCMA_ATOMS; i += 32)
        posArr[sAtomIdx[i]] = sPos[i];
    return;
#else
    LOCAL int groupConverged;
#ifdef USE_MIXED_PRECISION
    computeCCMAConstraintDirections(constraintAtoms, constraintDistance, atomPositions, posqCorrection);
#else
    computeCCMAConstraintDirections(constraintAtoms, constraintDistance, atomPositions);
#endif
    for (int iteration = 0; iteration < 150; iteration++) {
        SYNC_THREADS
        if (constrainVelocities)
            computeCCMAVelocityConstraintForce(constraintAtoms, constraintDistance, velm, reducedMass,
                    delta1, tol, iteration, &groupConverged);
        else
            computeCCMAPositionConstraintForce(constraintAtoms, constraintDistance, posDelta, reducedMass,
                    delta1, tol, iteration, &groupConverged);
        SYNC_THREADS
        multiplyByCCMAConstraintMatrix(delta1, delta2, constraintMatrixColumn, constraintMatrixValue, iteration);
        SYNC_THREADS
        if (constrainVelocities)
            updateCCMAAtomPositions(atoms, numAtomConstraints, atomConstraints, constraintDistance, velm, velm,
                    delta1, delta2, iteration);
        else
            updateCCMAAtomPositions(atoms, numAtomConstraints, atomConstraints, constraintDistance, posDelta, velm,
                    delta1, delta2, iteration);
        SYNC_THREADS
        if (groupConverged)
            return;
    }
#endif
}

/**
 * Compute the positions of virtual sites
 */
KERNEL void computeVirtualSites(GLOBAL real4* RESTRICT posq, GLOBAL real4* RESTRICT posqCorrection,
        GLOBAL const int4* RESTRICT avg2Atoms, GLOBAL const real2* RESTRICT avg2Weights,
        GLOBAL const int4* RESTRICT avg3Atoms, GLOBAL const real4* RESTRICT avg3Weights,
        GLOBAL const int4* RESTRICT outOfPlaneAtoms, GLOBAL const real4* RESTRICT outOfPlaneWeights,
        GLOBAL const int* RESTRICT localCoordsIndex, GLOBAL const int* RESTRICT localCoordsAtoms,
        GLOBAL const real* RESTRICT localCoordsWeights, GLOBAL const real4* RESTRICT localCoordsPos,
        GLOBAL const int* RESTRICT localCoordsStartIndex, GLOBAL const int2* RESTRICT symmetryAtoms,
        GLOBAL const real4* RESTRICT symmetryMatrix, GLOBAL const real4* RESTRICT symmetryOffset,
        GLOBAL const int* RESTRICT symmetryUseBox, real4 periodicBoxVecX, real4 periodicBoxVecY,
        real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const int* RESTRICT vsiteStage, int currentStage) {
    
    // Two particle average sites.
    
    for (int index = GLOBAL_ID; index < NUM_2_AVERAGE; index += GLOBAL_SIZE) {
        int4 atoms = avg2Atoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real2 weights = avg2Weights[index];
        mixed4 pos = loadPos(posq, posqCorrection, atoms.x);
        mixed4 pos1 = loadPos(posq, posqCorrection, atoms.y);
        mixed4 pos2 = loadPos(posq, posqCorrection, atoms.z);
        pos.x = pos1.x*weights.x + pos2.x*weights.y;
        pos.y = pos1.y*weights.x + pos2.y*weights.y;
        pos.z = pos1.z*weights.x + pos2.z*weights.y;
        storePos(posq, posqCorrection, atoms.x, pos);
    }
    
    // Three particle average sites.
    
    for (int index = GLOBAL_ID; index < NUM_3_AVERAGE; index += GLOBAL_SIZE) {
        int4 atoms = avg3Atoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real4 weights = avg3Weights[index];
        mixed4 pos = loadPos(posq, posqCorrection, atoms.x);
        mixed4 pos1 = loadPos(posq, posqCorrection, atoms.y);
        mixed4 pos2 = loadPos(posq, posqCorrection, atoms.z);
        mixed4 pos3 = loadPos(posq, posqCorrection, atoms.w);
        pos.x = pos1.x*weights.x + pos2.x*weights.y + pos3.x*weights.z;
        pos.y = pos1.y*weights.x + pos2.y*weights.y + pos3.y*weights.z;
        pos.z = pos1.z*weights.x + pos2.z*weights.y + pos3.z*weights.z;
        storePos(posq, posqCorrection, atoms.x, pos);
    }
    
    // Out of plane sites.
    
    for (int index = GLOBAL_ID; index < NUM_OUT_OF_PLANE; index += GLOBAL_SIZE) {
        int4 atoms = outOfPlaneAtoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real4 weights = outOfPlaneWeights[index];
        mixed4 pos = loadPos(posq, posqCorrection, atoms.x);
        mixed4 pos1 = loadPos(posq, posqCorrection, atoms.y);
        mixed4 pos2 = loadPos(posq, posqCorrection, atoms.z);
        mixed4 pos3 = loadPos(posq, posqCorrection, atoms.w);
        mixed4 v12 = pos2-pos1;
        mixed4 v13 = pos3-pos1;
        mixed4 cr = cross(v12, v13);
        pos.x = pos1.x + v12.x*weights.x + v13.x*weights.y + cr.x*weights.z;
        pos.y = pos1.y + v12.y*weights.x + v13.y*weights.y + cr.y*weights.z;
        pos.z = pos1.z + v12.z*weights.x + v13.z*weights.y + cr.z*weights.z;
        storePos(posq, posqCorrection, atoms.x, pos);
    }
    
    // Local coordinates sites.
    
    for (int index = GLOBAL_ID; index < NUM_LOCAL_COORDS; index += GLOBAL_SIZE) {
        int siteAtomIndex = localCoordsIndex[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[siteAtomIndex] != currentStage)
            continue;
#endif
        int start = localCoordsStartIndex[index];
        int end = localCoordsStartIndex[index+1];
        mixed3 origin = make_mixed3(0), xdir = make_mixed3(0), ydir = make_mixed3(0);
        for (int j = start; j < end; j++) {
            mixed3 pos = trimTo3(loadPos(posq, posqCorrection, localCoordsAtoms[j]));
            origin += pos*localCoordsWeights[3*j];
            xdir += pos*localCoordsWeights[3*j+1];
            ydir += pos*localCoordsWeights[3*j+2];
        }
        mixed3 zdir = cross(xdir, ydir);
        mixed normXdir = sqrt(xdir.x*xdir.x+xdir.y*xdir.y+xdir.z*xdir.z);
        mixed normZdir = sqrt(zdir.x*zdir.x+zdir.y*zdir.y+zdir.z*zdir.z);
        mixed invNormXdir = (normXdir > 0 ? 1/normXdir : 0);
        mixed invNormZdir = (normZdir > 0 ? 1/normZdir : 0);
        xdir *= invNormXdir;
        zdir *= invNormZdir;
        ydir = cross(zdir, xdir);
        real4 localPosition_4 = localCoordsPos[index];
        mixed3 localPosition = make_mixed3(localPosition_4.x, localPosition_4.y, localPosition_4.z);
        mixed4 pos = loadPos(posq, posqCorrection, siteAtomIndex);
        pos.x = origin.x + xdir.x*localPosition.x + ydir.x*localPosition.y + zdir.x*localPosition.z;
        pos.y = origin.y + xdir.y*localPosition.x + ydir.y*localPosition.y + zdir.y*localPosition.z;
        pos.z = origin.z + xdir.z*localPosition.x + ydir.z*localPosition.y + zdir.z*localPosition.z;
        storePos(posq, posqCorrection, siteAtomIndex, pos);
    }

    // Symmetry sites.

    for (int index = GLOBAL_ID; index < NUM_SYMMETRY; index += GLOBAL_SIZE) {
        int2 atoms = symmetryAtoms[index];
        real4 Rx = symmetryMatrix[3*index];
        real4 Ry = symmetryMatrix[3*index+1];
        real4 Rz = symmetryMatrix[3*index+2];
        real4 v = symmetryOffset[index];
        int useBoxVectors = symmetryUseBox[index];
        mixed4 pos = loadPos(posq, posqCorrection, atoms.x);
        mixed4 r = loadPos(posq, posqCorrection, atoms.y);
        if (useBoxVectors) {
            r.x = r.x*recipBoxVecX.x + r.y*recipBoxVecY.x + r.z*recipBoxVecZ.x;
            r.y = r.y*recipBoxVecY.y + r.z*recipBoxVecZ.y,
            r.z = r.z*recipBoxVecZ.z;
        }
        pos.x = Rx.x*r.x + Rx.y*r.y + Rx.z*r.z + v.x;
        pos.y = Ry.x*r.x + Ry.y*r.y + Ry.z*r.z + v.y;
        pos.z = Rz.x*r.x + Rz.y*r.y + Rz.z*r.z + v.z;
        if (useBoxVectors) {
            pos.x = pos.x*periodicBoxVecX.x + pos.y*periodicBoxVecY.x + pos.z*periodicBoxVecZ.x;
            pos.y = pos.y*periodicBoxVecY.y + pos.z*periodicBoxVecZ.y,
            pos.z = pos.z*periodicBoxVecZ.z;
        }
        storePos(posq, posqCorrection, atoms.x, pos);
    }
}

inline DEVICE real3 loadForce(int index, GLOBAL const mm_long* RESTRICT force) {
    real scale = 1/((real) 0x100000000);
    return make_real3(scale*force[index], scale*force[index+PADDED_NUM_ATOMS], scale*force[index+PADDED_NUM_ATOMS*2]);
}

inline DEVICE void addForce(int index, GLOBAL mm_long* RESTRICT force, real3 value) {
    GLOBAL mm_ulong* f = (GLOBAL mm_ulong*) force;
#ifdef HAS_OVERLAPPING_VSITES
    ATOMIC_ADD(&f[index], (mm_ulong) realToFixedPoint(value.x));
    ATOMIC_ADD(&f[index+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(value.y));
    ATOMIC_ADD(&f[index+PADDED_NUM_ATOMS*2], (mm_ulong) realToFixedPoint(value.z));
#else
    f[index] += (mm_ulong) realToFixedPoint(value.x);
    f[index+PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(value.y);
    f[index+PADDED_NUM_ATOMS*2] += (mm_ulong) realToFixedPoint(value.z);
#endif
}

/**
 * Distribute forces from virtual sites to the atoms they are based on.
 */
KERNEL void distributeVirtualSiteForces(GLOBAL const real4* RESTRICT posq, GLOBAL const real4* RESTRICT posqCorrection, GLOBAL mm_long* RESTRICT force,
        GLOBAL const int4* RESTRICT avg2Atoms, GLOBAL const real2* RESTRICT avg2Weights,
        GLOBAL const int4* RESTRICT avg3Atoms, GLOBAL const real4* RESTRICT avg3Weights,
        GLOBAL const int4* RESTRICT outOfPlaneAtoms, GLOBAL const real4* RESTRICT outOfPlaneWeights,
        GLOBAL const int* RESTRICT localCoordsIndex, GLOBAL const int* RESTRICT localCoordsAtoms,
        GLOBAL const real* RESTRICT localCoordsWeights, GLOBAL const real4* RESTRICT localCoordsPos,
        GLOBAL const int* RESTRICT localCoordsStartIndex, GLOBAL const int2* RESTRICT symmetryAtoms,
        GLOBAL const real4* RESTRICT symmetryMatrix, GLOBAL const real4* RESTRICT symmetryOffset,
        GLOBAL const int* RESTRICT symmetryUseBox, real4 periodicBoxVecX, real4 periodicBoxVecY,
        real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const int* RESTRICT vsiteStage, int currentStage) {
    
    // Two particle average sites.
    
    for (int index = GLOBAL_ID; index < NUM_2_AVERAGE; index += GLOBAL_SIZE) {
        int4 atoms = avg2Atoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real2 weights = avg2Weights[index];
        real3 f = loadForce(atoms.x, force);
        addForce(atoms.y, force, f*weights.x);
        addForce(atoms.z, force, f*weights.y);
    }
    
    // Three particle average sites.
    
    for (int index = GLOBAL_ID; index < NUM_3_AVERAGE; index += GLOBAL_SIZE) {
        int4 atoms = avg3Atoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real4 weights = avg3Weights[index];
        real3 f = loadForce(atoms.x, force);
        addForce(atoms.y, force, f*weights.x);
        addForce(atoms.z, force, f*weights.y);
        addForce(atoms.w, force, f*weights.z);
    }
    
    // Out of plane sites.
    
    for (int index = GLOBAL_ID; index < NUM_OUT_OF_PLANE; index += GLOBAL_SIZE) {
        int4 atoms = outOfPlaneAtoms[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[atoms.x] != currentStage)
            continue;
#endif
        real4 weights = outOfPlaneWeights[index];
        mixed4 pos1 = loadPos(posq, posqCorrection, atoms.y);
        mixed4 pos2 = loadPos(posq, posqCorrection, atoms.z);
        mixed4 pos3 = loadPos(posq, posqCorrection, atoms.w);
        mixed4 v12 = pos2-pos1;
        mixed4 v13 = pos3-pos1;
        real3 f = loadForce(atoms.x, force);
        real3 fp2 = make_real3((real) (weights.x*f.x - weights.z*v13.z*f.y + weights.z*v13.y*f.z),
                   (real) (weights.z*v13.z*f.x + weights.x*f.y - weights.z*v13.x*f.z),
                   (real) (-weights.z*v13.y*f.x + weights.z*v13.x*f.y + weights.x*f.z));
        real3 fp3 = make_real3((real) (weights.y*f.x + weights.z*v12.z*f.y - weights.z*v12.y*f.z),
                   (real) (-weights.z*v12.z*f.x + weights.y*f.y + weights.z*v12.x*f.z),
                   (real) (weights.z*v12.y*f.x - weights.z*v12.x*f.y + weights.y*f.z));
        addForce(atoms.y, force, f-fp2-fp3);
        addForce(atoms.z, force, fp2);
        addForce(atoms.w, force, fp3);
    }
    
    // Local coordinates sites.
    
    for (int index = GLOBAL_ID; index < NUM_LOCAL_COORDS; index += GLOBAL_SIZE) {
        int siteAtomIndex = localCoordsIndex[index];
#ifdef MULTIPLE_VSITE_STAGES
        if (vsiteStage[siteAtomIndex] != currentStage)
            continue;
#endif
        int start = localCoordsStartIndex[index];
        int end = localCoordsStartIndex[index+1];
        mixed3 origin = make_mixed3(0), xdir = make_mixed3(0), ydir = make_mixed3(0);
        for (int j = start; j < end; j++) {
            mixed3 pos = trimTo3(loadPos(posq, posqCorrection, localCoordsAtoms[j]));
            origin += pos*localCoordsWeights[3*j];
            xdir += pos*localCoordsWeights[3*j+1];
            ydir += pos*localCoordsWeights[3*j+2];
        }
        mixed3 zdir = cross(xdir, ydir);
        mixed normXdir = sqrt(xdir.x*xdir.x+xdir.y*xdir.y+xdir.z*xdir.z);
        mixed normZdir = sqrt(zdir.x*zdir.x+zdir.y*zdir.y+zdir.z*zdir.z);
        mixed invNormXdir = (normXdir > 0 ? 1/normXdir : 0);
        mixed invNormZdir = (normZdir > 0 ? 1/normZdir : 0);
        mixed3 dx = xdir*invNormXdir;
        mixed3 dz = zdir*invNormZdir;
        mixed3 dy = cross(dz, dx);
        real4 localPosition_4 = localCoordsPos[index];
        mixed3 localPosition = make_mixed3(localPosition_4.x, localPosition_4.y, localPosition_4.z);

        // The derivatives for this case are very complicated.  They were computed with SymPy then simplified by hand.

        real3 f = loadForce(siteAtomIndex, force);
        mixed3 fp1 = localPosition*f.x;
        mixed3 fp2 = localPosition*f.y;
        mixed3 fp3 = localPosition*f.z;
        for (int j = start; j < end; j++) {
            real originWeight = localCoordsWeights[3*j];
            real wx = localCoordsWeights[3*j+1];
            real wy = localCoordsWeights[3*j+2];
            mixed wxScaled = wx*invNormXdir;
            mixed t1 = (wx*ydir.x-wy*xdir.x)*invNormZdir;
            mixed t2 = (wx*ydir.y-wy*xdir.y)*invNormZdir;
            mixed t3 = (wx*ydir.z-wy*xdir.z)*invNormZdir;
            mixed sx = t3*dz.y-t2*dz.z;
            mixed sy = t1*dz.z-t3*dz.x;
            mixed sz = t2*dz.x-t1*dz.y;
            real3 fresult = make_real3(0);
            fresult.x += fp1.x*wxScaled*(1-dx.x*dx.x) + fp1.z*(dz.x*sx   ) + fp1.y*((-dx.x*dy.x     )*wxScaled + dy.x*sx - dx.y*t2 - dx.z*t3) + f.x*originWeight;
            fresult.y += fp1.x*wxScaled*( -dx.x*dx.y) + fp1.z*(dz.x*sy+t3) + fp1.y*((-dx.y*dy.x-dz.z)*wxScaled + dy.x*sy + dx.y*t1);
            fresult.z += fp1.x*wxScaled*( -dx.x*dx.z) + fp1.z*(dz.x*sz-t2) + fp1.y*((-dx.z*dy.x+dz.y)*wxScaled + dy.x*sz + dx.z*t1);
            fresult.x += fp2.x*wxScaled*( -dx.y*dx.x) + fp2.z*(dz.y*sx-t3) - fp2.y*(( dx.x*dy.y-dz.z)*wxScaled - dy.y*sx - dx.x*t2);
            fresult.y += fp2.x*wxScaled*(1-dx.y*dx.y) + fp2.z*(dz.y*sy   ) - fp2.y*(( dx.y*dy.y     )*wxScaled - dy.y*sy + dx.x*t1 + dx.z*t3) + f.y*originWeight;
            fresult.z += fp2.x*wxScaled*( -dx.y*dx.z) + fp2.z*(dz.y*sz+t1) - fp2.y*(( dx.z*dy.y+dz.x)*wxScaled - dy.y*sz - dx.z*t2);
            fresult.x += fp3.x*wxScaled*( -dx.z*dx.x) + fp3.z*(dz.z*sx+t2) + fp3.y*((-dx.x*dy.z-dz.y)*wxScaled + dy.z*sx + dx.x*t3);
            fresult.y += fp3.x*wxScaled*( -dx.z*dx.y) + fp3.z*(dz.z*sy-t1) + fp3.y*((-dx.y*dy.z+dz.x)*wxScaled + dy.z*sy + dx.y*t3);
            fresult.z += fp3.x*wxScaled*(1-dx.z*dx.z) + fp3.z*(dz.z*sz   ) + fp3.y*((-dx.z*dy.z     )*wxScaled + dy.z*sz - dx.x*t1 - dx.y*t2) + f.z*originWeight;
            addForce(localCoordsAtoms[j], force, fresult);
        }
    }

    // Symmetry sites.

    for (int index = GLOBAL_ID; index < NUM_SYMMETRY; index += GLOBAL_SIZE) {
        int2 atoms = symmetryAtoms[index];
        real4 Rx = symmetryMatrix[3*index];
        real4 Ry = symmetryMatrix[3*index+1];
        real4 Rz = symmetryMatrix[3*index+2];
        real4 v = symmetryOffset[index];
        int useBoxVectors = symmetryUseBox[index];
        real3 f = loadForce(atoms.x, force);
        if (useBoxVectors) {
            f.x = f.x*periodicBoxVecX.x + f.y*periodicBoxVecY.x + f.z*periodicBoxVecZ.x;
            f.y = f.y*periodicBoxVecY.y + f.z*periodicBoxVecZ.y,
            f.z = f.z*periodicBoxVecZ.z;
        }
        real3 f1 = make_real3(Rx.x*f.x + Ry.x*f.y + Rz.x*f.z,
                              Rx.y*f.x + Ry.y*f.y + Rz.y*f.z,
                              Rx.z*f.x + Ry.z*f.y + Rz.z*f.z);
        if (useBoxVectors) {
            f1.x = f1.x*recipBoxVecX.x + f1.y*recipBoxVecY.x + f1.z*recipBoxVecZ.x;
            f1.y = f1.y*recipBoxVecY.y + f1.z*recipBoxVecZ.y,
            f1.z = f1.z*recipBoxVecZ.z;
        }
        addForce(atoms.y, force, f1);
    }
}

/**
 * Copy the distributed forces from the long buffer back to the float buffer.
 */
KERNEL void saveDistributedForces(GLOBAL const mm_long* RESTRICT longForces, GLOBAL real4* RESTRICT forces) {
    for (int index = GLOBAL_ID; index < NUM_ATOMS; index += GLOBAL_SIZE) {
        real3 f = loadForce(index, longForces);
        forces[index] = make_real4(f.x, f.y, f.z, 0);
    }
}

/**
 * Apply a time shift to the velocities before computing kinetic energy.
 */
KERNEL void timeShiftVelocities(GLOBAL mixed4* RESTRICT velm, GLOBAL const mm_long* RESTRICT force, real timeShift) {
    const mixed scale = timeShift/(mixed) 0x100000000;
    for (int index = GLOBAL_ID; index < NUM_ATOMS; index += GLOBAL_SIZE) {
        mixed4 velocity = velm[index];
        if (velocity.w != 0.0) {
            velocity.x += scale*force[index]*velocity.w;
            velocity.y += scale*force[index+PADDED_NUM_ATOMS]*velocity.w;
            velocity.z += scale*force[index+PADDED_NUM_ATOMS*2]*velocity.w;
            velm[index] = velocity;
        }
    }
}

/**
 * Compute the total kinetic energy.
 */
KERNEL void computeKineticEnergy(GLOBAL mixed4* RESTRICT velm, GLOBAL mixed* result) {
    LOCAL mixed tempBuffer[KE_WORK_GROUP_SIZE];
    mixed sum = 0;
    for (unsigned int index = GLOBAL_ID; index < NUM_ATOMS; index += GLOBAL_SIZE) {
        mixed4 v = velm[index];
        if (v.w != 0)
            sum += (v.x*v.x+v.y*v.y+v.z*v.z)/v.w;
    }
    tempBuffer[LOCAL_ID] = sum;
    for (int i = 1; i < KE_WORK_GROUP_SIZE; i *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < KE_WORK_GROUP_SIZE)
            tempBuffer[LOCAL_ID] += tempBuffer[LOCAL_ID+i];
    }
    if (LOCAL_ID == 0)
        result[GROUP_ID] = 0.5f*tempBuffer[0];
}
