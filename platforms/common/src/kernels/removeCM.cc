/**
 * Calculate the center of mass momentum.
 */

KERNEL void calcCenterOfMassMomentum(int numAtoms, GLOBAL const mixed4* RESTRICT velm, GLOBAL float4* RESTRICT cmMomentum) {
    float4 cm = make_float4(0);
    for (int index = GLOBAL_ID; index < numAtoms; index += GLOBAL_SIZE) {
        mixed4 velocity = velm[index];
        if (velocity.w != 0) {
            float mass = 1.0f / (float) velocity.w;
            cm.x += (float) velocity.x * mass;
            cm.y += (float) velocity.y * mass;
            cm.z += (float) velocity.z * mass;
        }
    }

    // Sum the threads in this group.

#ifdef __CUDACC__
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        cm.x += __shfl_xor_sync(0xffffffff, cm.x, offset);
        cm.y += __shfl_xor_sync(0xffffffff, cm.y, offset);
        cm.z += __shfl_xor_sync(0xffffffff, cm.z, offset);
    }
    LOCAL float4 warpSum[8];
    const int lane = LOCAL_ID & 31;
    const int warpId = LOCAL_ID >> 5;
    if (lane == 0)
        warpSum[warpId] = cm;
    SYNC_THREADS;
    if (warpId == 0) {
        int numWarps = LOCAL_SIZE >> 5;
        float4 s = (lane < numWarps ? warpSum[lane] : make_float4(0));
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            s.x += __shfl_xor_sync(0xffffffff, s.x, offset);
            s.y += __shfl_xor_sync(0xffffffff, s.y, offset);
            s.z += __shfl_xor_sync(0xffffffff, s.z, offset);
        }
        if (lane == 0)
            cmMomentum[GROUP_ID] = s;
    }
#else
    LOCAL float4 temp[256];
    int thread = LOCAL_ID;
    temp[thread] = cm;
    SYNC_THREADS;
    for (int offset = LOCAL_SIZE >> 1; offset > 0; offset >>= 1) {
        if (thread < offset)
            temp[thread] += temp[thread+offset];
        SYNC_THREADS;
    }
    if (thread == 0)
        cmMomentum[GROUP_ID] = temp[0];
#endif
}

/**
 * Remove center of mass motion.
 */

KERNEL void removeCenterOfMassMomentum(int numAtoms, GLOBAL mixed4* RESTRICT velm, GLOBAL const float4* RESTRICT cmMomentum) {
    // First sum all of the momenta that were calculated by individual groups.

    float4 cm = make_float4(0);
    for (int index = LOCAL_ID; index < NUM_GROUPS; index += LOCAL_SIZE)
        cm += cmMomentum[index];
#ifdef __CUDACC__
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        cm.x += __shfl_xor_sync(0xffffffff, cm.x, offset);
        cm.y += __shfl_xor_sync(0xffffffff, cm.y, offset);
        cm.z += __shfl_xor_sync(0xffffffff, cm.z, offset);
    }
    LOCAL float4 warpSum[8];
    const int lane = LOCAL_ID & 31;
    const int warpId = LOCAL_ID >> 5;
    if (lane == 0)
        warpSum[warpId] = cm;
    SYNC_THREADS;
    if (warpId == 0) {
        int numWarps = LOCAL_SIZE >> 5;
        float4 s = (lane < numWarps ? warpSum[lane] : make_float4(0));
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            s.x += __shfl_xor_sync(0xffffffff, s.x, offset);
            s.y += __shfl_xor_sync(0xffffffff, s.y, offset);
            s.z += __shfl_xor_sync(0xffffffff, s.z, offset);
        }
        if (lane == 0)
            warpSum[0] = make_float4(INVERSE_TOTAL_MASS*s.x, INVERSE_TOTAL_MASS*s.y, INVERSE_TOTAL_MASS*s.z, 0);
    }
    SYNC_THREADS;
    cm = warpSum[0];
#else
    LOCAL float4 temp[256];
    int thread = LOCAL_ID;
    temp[thread] = cm;
    SYNC_THREADS;
    for (int offset = LOCAL_SIZE >> 1; offset > 0; offset >>= 1) {
        if (thread < offset)
            temp[thread] += temp[thread+offset];
        SYNC_THREADS;
    }
    cm = make_float4(INVERSE_TOTAL_MASS*temp[0].x, INVERSE_TOTAL_MASS*temp[0].y, INVERSE_TOTAL_MASS*temp[0].z, 0);
#endif

    // Now remove the center of mass velocity from each atom.

    for (int index = GLOBAL_ID; index < numAtoms; index += GLOBAL_SIZE) {
        mixed4 v = velm[index];
        v.x -= cm.x;
        v.y -= cm.y;
        v.z -= cm.z;
        velm[index] = v;
    }
}
