KERNEL void findAtomGridIndex(GLOBAL const real4* RESTRICT posq, GLOBAL int2* RESTRICT pmeAtomGridIndex,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
    ) {
    // Compute the index of the grid point each atom is associated with.

    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        real4 pos = posq[atom];
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);
        pmeAtomGridIndex[atom] = make_int2(atom, gridIndex.x*GRID_SIZE_Y*GRID_SIZE_Z+gridIndex.y*GRID_SIZE_Z+gridIndex.z);
    }
}

KERNEL void gridSpreadCharge(GLOBAL const real4* RESTRICT posq,
#ifdef USE_FIXED_POINT_32_CHARGE_SPREADING
        GLOBAL int* RESTRICT pmeGrid,
#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real* RESTRICT pmeGrid,
#endif
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, GLOBAL const int2* RESTRICT pmeAtomGridIndex,
#ifdef CHARGE_FROM_SIGEPS
        GLOBAL const float2* RESTRICT sigmaEpsilon
#else
        GLOBAL const real* RESTRICT charges
#endif
        ) {
#if defined(USE_WARP_PME) && PME_ORDER == 5
    for (int i = GLOBAL_ID; i < NUM_ATOMS*5; i += GLOBAL_SIZE) {
        int atomIdx = i / 5;
        int iz = i - 5*atomIdx;
        int atom = pmeAtomGridIndex[atomIdx].x;
        real4 pos = posq[atom];
#ifdef CHARGE_FROM_SIGEPS
        const float2 sigEps = sigmaEpsilon[atom];
        const real charge = 8*sigEps.x*sigEps.x*sigEps.x*sigEps.y;
#else
        const real charge = (CHARGE)*EPSILON_FACTOR;
#endif
        if (charge == 0)
            continue;
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);
        const real inv3 = (real) (1.0 / 3.0);
        real bx[5], by[5];
        {
            real dr = t.x - (int) t.x;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            bx[4] = (real) 0.25 * dr * c3;
            bx[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            bx[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            bx[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            bx[0] = (real) 0.25 * om * c0;
        }
        {
            real dr = t.y - (int) t.y;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            by[4] = (real) 0.25 * dr * c3;
            by[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            by[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            by[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            by[0] = (real) 0.25 * om * c0;
        }
        real dz;
        {
            real dr = t.z - (int) t.z;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            real bz0 = (real) 0.25 * om * c0;
            real bz1 = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            real bz2 = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            real bz3 = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            real bz4 = (real) 0.25 * dr * c3;
#ifdef USE_FIXED_POINT_32_CHARGE_SPREADING
            dz = (iz == 0 ? bz0 : (iz == 1 ? bz1 : (iz == 2 ? bz2 : (iz == 3 ? bz3 : bz4)))) * (charge * PME_FIXED_SCALE);
#else
            dz = (iz == 0 ? bz0 : (iz == 1 ? bz1 : (iz == 2 ? bz2 : (iz == 3 ? bz3 : bz4)))) * charge;
#endif
        }
        int zindex = gridIndex.z + iz;
        zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        int yidx[5];
        #pragma unroll
        for (int iy = 0; iy < 5; iy++) {
            int y = gridIndex.y + iy;
            y -= (y >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
            yidx[iy] = y * GRID_SIZE_Z + zindex;
        }
        #pragma unroll
        for (int ix = 0; ix < 5; ix++) {
            int xbase = gridIndex.x + ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase *= (GRID_SIZE_Y * GRID_SIZE_Z);
            real dzdx = dz * bx[ix];
            #pragma unroll
            for (int iy = 0; iy < 5; iy++) {
                int index = xbase + yidx[iy];
                real add = dzdx * by[iy];
#ifdef USE_FIXED_POINT_32_CHARGE_SPREADING
                int ival = __float2int_rn(add);
                if (ival != 0)
                    ATOMIC_ADD(&pmeGrid[index], ival);
#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)
                ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(add));
#else
                ATOMIC_ADD(&pmeGrid[index], add);
#endif
            }
        }
    }
#else
    // Process the atoms in spatially sorted order.  This improves efficiency when writing
    // the grid values.  PME_ORDER threads process one atom.

    real3 data[PME_ORDER];
    const real scale = RECIP((real) (PME_ORDER-1));
    for (int i = GLOBAL_ID; i < NUM_ATOMS*PME_ORDER; i += GLOBAL_SIZE) {
        int atom = pmeAtomGridIndex[i/PME_ORDER].x;
        real4 pos = posq[atom];
#ifdef CHARGE_FROM_SIGEPS
        const float2 sigEps = sigmaEpsilon[atom];
        const real charge = 8*sigEps.x*sigEps.x*sigEps.x*sigEps.y;
#else
        const real charge = (CHARGE)*EPSILON_FACTOR;
#endif
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);
        if (charge == 0)
            continue;

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real3 dr = make_real3(t.x-(int) t.x, t.y-(int) t.y, t.z-(int) t.z);
        data[PME_ORDER-1] = make_real3(0);
        data[1] = dr;
        data[0] = make_real3(1)-dr;
        for (int j = 3; j < PME_ORDER; j++) {
            real div = RECIP((real) (j-1));
            data[j-1] = div*dr*data[j-2];
            for (int k = 1; k < (j-1); k++)
                data[j-k-1] = div*((dr+make_real3(k))*data[j-k-2] + (make_real3(j-k)-dr)*data[j-k-1]);
            data[0] = div*(make_real3(1)-dr)*data[0];
        }
        data[PME_ORDER-1] = scale*dr*data[PME_ORDER-2];
        for (int j = 1; j < (PME_ORDER-1); j++)
            data[PME_ORDER-j-1] = scale*((dr+make_real3(j))*data[PME_ORDER-j-2] + (make_real3(PME_ORDER-j)-dr)*data[PME_ORDER-j-1]);
        data[0] = scale*(make_real3(1)-dr)*data[0];

        // Spread the charge from this atom onto each grid point.  PME_ORDER threads access
        // consecutive addresses.

        int iz = i%PME_ORDER;
        int zindex = gridIndex.z+iz;
        zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        real dz = 0;
        for (int i = 0; i < PME_ORDER; i++) {
            dz = i == iz ? data[i].z : dz;
        }
        dz *= charge;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = gridIndex.x+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real dzdx = dz*data[ix].x;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = gridIndex.y+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = ybase*GRID_SIZE_Z;
                int index = xbase + ybase + zindex;
                real add = dzdx*data[iy].y;
#ifdef USE_FIXED_POINT_32_CHARGE_SPREADING
                ATOMIC_ADD(&pmeGrid[index], __float2int_rn(add * PME_FIXED_SCALE));
#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)
                ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(add));
#if defined(__GFX12__)
                // Workaround for rare cases when few values of pmeGrid are very large and
                // incorrect. The cause is unknown. Why this workaround or other irrelevant
                // changes like printf help is also unknown.
                asm volatile("s_wait_storecnt 0x0");
#endif
#else
                ATOMIC_ADD(&pmeGrid[index], add);
#endif
            }
        }
    }
#endif
}

#ifdef USE_FIXED_POINT_32_CHARGE_SPREADING

KERNEL void finishSpreadCharge(GLOBAL int* grid) {
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    const unsigned int gridSize4 = gridSize >> 2;
    GLOBAL int4* grid4 = (GLOBAL int4*) grid;
    for (unsigned int index = GLOBAL_ID; index < gridSize4; index += GLOBAL_SIZE) {
        int4 v = grid4[index];
        grid4[index] = make_int4(
            __float_as_int(v.x * PME_INV_FIXED_SCALE),
            __float_as_int(v.y * PME_INV_FIXED_SCALE),
            __float_as_int(v.z * PME_INV_FIXED_SCALE),
            __float_as_int(v.w * PME_INV_FIXED_SCALE));
    }
    if (GLOBAL_ID == 0) {
        for (unsigned int index = gridSize4 << 2; index < gridSize; index++)
            grid[index] = __float_as_int(grid[index] * PME_INV_FIXED_SCALE);
    }
}

#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)

KERNEL void finishSpreadCharge(
        GLOBAL const mm_long* RESTRICT grid1,
        GLOBAL real* RESTRICT grid2) {
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    real scale = 1/(real) 0x100000000;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        grid2[index] = scale*grid1[index];
    }
}

#endif

KERNEL void reciprocalConvolution(GLOBAL real2* RESTRICT pmeGrid, GLOBAL const real* RESTRICT pmeBsplineModuliX,
        GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#endif
        ) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    // R2C stores into a half complex matrix where the last dimension is cut by half
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#ifdef USE_LJPME
    const real recipScaleFactor = -(2*M_PI/6)*SQRT(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
    real bfac = M_PI / EWALD_ALPHA;
    real fac1 = 2*M_PI*M_PI*M_PI*SQRT(M_PI);
    real fac2 = EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA;
    real fac3 = -2*EWALD_ALPHA*M_PI*M_PI;
#else
    const real recipScaleFactor = RECIP(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
#endif

    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        // real indices
        int kx = index/(GRID_SIZE_Y*(GRID_SIZE_Z/2+1));
        int remainder = index-kx*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
        int ky = remainder/(GRID_SIZE_Z/2+1);
        int kz = remainder-ky*(GRID_SIZE_Z/2+1);
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        real mhx = mx*recipBoxVecX.x;
        real mhy = mx*recipBoxVecY.x+my*recipBoxVecY.y;
        real mhz = mx*recipBoxVecZ.x+my*recipBoxVecZ.y+mz*recipBoxVecZ.z;
        real bx = pmeBsplineModuliX[kx];
        real by = pmeBsplineModuliY[ky];
        real bz = pmeBsplineModuliZ[kz];
        real2 grid = pmeGrid[index];
        real m2 = mhx*mhx+mhy*mhy+mhz*mhz;
#ifdef USE_LJPME
        real denom = recipScaleFactor/(bx*by*bz);
        real m = SQRT(m2);
        real m3 = m*m2;
        real b = bfac*m;
        real expfac = -b*b;
        real expterm = EXP(expfac);
        real erfcterm = ERFC(b);
        real eterm = (fac1*erfcterm*m3 + expterm*(fac2 + fac3*m2)) * denom;
        pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
#else
        real denom = m2*bx*by*bz;
        real eterm = recipScaleFactor*EXP(-RECIP_EXP_FACTOR*m2)/denom;
        if (kx != 0 || ky != 0 || kz != 0) {
            pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
        } else {
            pmeGrid[index] = make_real2(0);
        }
#endif
    }
}

KERNEL void reciprocalConvolutionAndEnergy(GLOBAL real2* RESTRICT pmeGrid, GLOBAL mixed* RESTRICT energyBuffer,
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#endif
        ) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#ifdef USE_LJPME
    const real recipScaleFactor = -(2*M_PI/6)*SQRT(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
    real bfac = M_PI / EWALD_ALPHA;
    real fac1 = 2*M_PI*M_PI*M_PI*SQRT(M_PI);
    real fac2 = EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA;
    real fac3 = -2*EWALD_ALPHA*M_PI*M_PI;
#else
    const real recipScaleFactor = RECIP(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
#endif
    mixed energy = 0;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        int kx = index/(GRID_SIZE_Y*(GRID_SIZE_Z/2+1));
        int remainder = index-kx*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
        int ky = remainder/(GRID_SIZE_Z/2+1);
        int kz = remainder-ky*(GRID_SIZE_Z/2+1);
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        real mhx = mx*recipBoxVecX.x;
        real mhy = mx*recipBoxVecY.x+my*recipBoxVecY.y;
        real mhz = mx*recipBoxVecZ.x+my*recipBoxVecZ.y+mz*recipBoxVecZ.z;
        real bx = pmeBsplineModuliX[kx];
        real by = pmeBsplineModuliY[ky];
        real bz = pmeBsplineModuliZ[kz];
        real2 grid = pmeGrid[index];
        real m2 = mhx*mhx+mhy*mhy+mhz*mhz;
        real weight = (kz == 0 || ((GRID_SIZE_Z & 1) == 0 && kz == GRID_SIZE_Z/2)) ? (real) 0.5 : (real) 1.0;
#ifdef USE_LJPME
        real denom = recipScaleFactor/(bx*by*bz);
        real m = SQRT(m2);
        real m3 = m*m2;
        real b = bfac*m;
        real expfac = -b*b;
        real expterm = EXP(expfac);
        real erfcterm = ERFC(b);
        real eterm = (fac1*erfcterm*m3 + expterm*(fac2 + fac3*m2)) * denom;
        pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
        energy += (mixed)(weight*eterm)*(mixed)(grid.x*grid.x + grid.y*grid.y);
#else
        if (kx != 0 || ky != 0 || kz != 0) {
            real bprod = bx*by*bz;
            real denom = m2*bprod;
            real eterm = recipScaleFactor*EXP(-RECIP_EXP_FACTOR*m2)/denom;
            pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
            real eWeight = weight * eterm;
            if (kz > 0 && 2*kz < GRID_SIZE_Z && (2*kx == GRID_SIZE_X || 2*ky == GRID_SIZE_Y)) {
                int kx2 = (kx == 0 ? 0 : GRID_SIZE_X - kx);
                int ky2 = (ky == 0 ? 0 : GRID_SIZE_Y - ky);
                int mx2 = (kx2 < (GRID_SIZE_X+1)/2) ? kx2 : (kx2-GRID_SIZE_X);
                int my2 = (ky2 < (GRID_SIZE_Y+1)/2) ? ky2 : (ky2-GRID_SIZE_Y);
                int mz2 = -kz;
                real mhx2 = mx2*recipBoxVecX.x;
                real mhy2 = mx2*recipBoxVecY.x+my2*recipBoxVecY.y;
                real mhz2 = mx2*recipBoxVecZ.x+my2*recipBoxVecZ.y+mz2*recipBoxVecZ.z;
                real m2_2 = mhx2*mhx2+mhy2*mhy2+mhz2*mhz2;
                real eterm2 = recipScaleFactor*EXP(-RECIP_EXP_FACTOR*m2_2)/(m2_2*bprod);
                eWeight = (real)0.5 * (eterm + eterm2);
            }
            energy += (mixed)eWeight*(mixed)(grid.x*grid.x + grid.y*grid.y);
        } else {
            pmeGrid[index] = make_real2(0);
        }
#endif
    }
    LOCAL mixed tempEnergy[256];
    tempEnergy[LOCAL_ID] = energy;
    SYNC_THREADS;
    for (unsigned int offset = LOCAL_SIZE >> 1; offset > 0; offset >>= 1) {
        if (LOCAL_ID < offset)
            tempEnergy[LOCAL_ID] += tempEnergy[LOCAL_ID + offset];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0) {
#if defined(USE_PME_STREAM) && !defined(USE_LJPME)
        energyBuffer[GROUP_ID] = tempEnergy[0];
#else
        energyBuffer[GROUP_ID] += tempEnergy[0];
#endif
    }
}

KERNEL void gridEvaluateEnergy(GLOBAL real2* RESTRICT pmeGrid, GLOBAL mixed* RESTRICT energyBuffer,
                      GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
                      real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    // R2C stores into a half complex matrix where the last dimension is cut by half
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
 #ifdef USE_LJPME
    const real recipScaleFactor = -(2*M_PI/6)*SQRT(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
    real bfac = M_PI / EWALD_ALPHA;
    real fac1 = 2*M_PI*M_PI*M_PI*SQRT(M_PI);
    real fac2 = EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA;
    real fac3 = -2*EWALD_ALPHA*M_PI*M_PI;
#else
    const real recipScaleFactor = RECIP(M_PI)*recipBoxVecX.x*recipBoxVecY.y*recipBoxVecZ.z;
#endif

    mixed energy = 0;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        // real indices
        int kx = index/(GRID_SIZE_Y*(GRID_SIZE_Z));
        int remainder = index-kx*GRID_SIZE_Y*(GRID_SIZE_Z);
        int ky = remainder/(GRID_SIZE_Z);
        int kz = remainder-ky*(GRID_SIZE_Z);
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        real mhx = mx*recipBoxVecX.x;
        real mhy = mx*recipBoxVecY.x+my*recipBoxVecY.y;
        real mhz = mx*recipBoxVecZ.x+my*recipBoxVecZ.y+mz*recipBoxVecZ.z;
        real m2 = mhx*mhx+mhy*mhy+mhz*mhz;
        real bx = pmeBsplineModuliX[kx];
        real by = pmeBsplineModuliY[ky];
        real bz = pmeBsplineModuliZ[kz];
#ifdef USE_LJPME
        real denom = recipScaleFactor/(bx*by*bz);
        real m = SQRT(m2);
        real m3 = m*m2;
        real b = bfac*m;
        real expfac = -b*b;
        real expterm = EXP(expfac);
        real erfcterm = ERFC(b);
        real eterm = (fac1*erfcterm*m3 + expterm*(fac2 + fac3*m2)) * denom;
#else
        real denom = m2*bx*by*bz;
        real eterm = recipScaleFactor*EXP(-RECIP_EXP_FACTOR*m2)/denom;
#endif
        if (kz >= (GRID_SIZE_Z/2+1)) {
            kx = ((kx == 0) ? kx : GRID_SIZE_X-kx);
            ky = ((ky == 0) ? ky : GRID_SIZE_Y-ky);
            kz = GRID_SIZE_Z-kz;
        }
        int indexInHalfComplexGrid = kz + ky*(GRID_SIZE_Z/2+1)+kx*(GRID_SIZE_Y*(GRID_SIZE_Z/2+1));
        real2 grid = pmeGrid[indexInHalfComplexGrid];
#ifndef USE_LJPME
        if (kx != 0 || ky != 0 || kz != 0)
#endif
            energy += eterm*(grid.x*grid.x + grid.y*grid.y);
    }
    LOCAL mixed tempEnergy[256];
    tempEnergy[LOCAL_ID] = 0.5f*energy;
    SYNC_THREADS;
    for (unsigned int offset = LOCAL_SIZE >> 1; offset > 0; offset >>= 1) {
        if (LOCAL_ID < offset)
            tempEnergy[LOCAL_ID] += tempEnergy[LOCAL_ID + offset];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0) {
#if defined(USE_PME_STREAM) && !defined(USE_LJPME)
        energyBuffer[GROUP_ID] = tempEnergy[0];
#else
        energyBuffer[GROUP_ID] += tempEnergy[0];
#endif
    }
}

KERNEL void gridInterpolateForce(GLOBAL const real4* RESTRICT posq, GLOBAL mm_ulong* RESTRICT forceBuffers, GLOBAL const real* RESTRICT pmeGrid,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, GLOBAL const int2* RESTRICT pmeAtomGridIndex,
#ifdef CHARGE_FROM_SIGEPS
        GLOBAL const float2* RESTRICT sigmaEpsilon
#else
        GLOBAL const real* RESTRICT charges
#endif
        ) {
#if defined(USE_WARP_PME) && PME_ORDER == 5
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        int atom = pmeAtomGridIndex[i].x;
        real4 pos = posq[atom];
#ifdef CHARGE_FROM_SIGEPS
        const float2 sigEps = sigmaEpsilon[atom];
        real q = 8*sigEps.x*sigEps.x*sigEps.x*sigEps.y;
#else
        real q = (CHARGE)*EPSILON_FACTOR;
#endif
        if (q == 0)
            continue;
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);
        const real inv3 = (real) (1.0 / 3.0);
        real bx[5], dbx[5], by[5], dby[5], bz0, bz1, bz2, bz3, bz4, dbz0, dbz1, dbz2, dbz3, dbz4;
        {
            real dr = t.x - (int) t.x;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            dbx[0] = -c0; dbx[1] = c0 - c1; dbx[2] = c1 - c2; dbx[3] = c2 - c3; dbx[4] = c3;
            bx[4] = (real) 0.25 * dr * c3;
            bx[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            bx[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            bx[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            bx[0] = (real) 0.25 * om * c0;
        }
        {
            real dr = t.y - (int) t.y;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            dby[0] = -c0; dby[1] = c0 - c1; dby[2] = c1 - c2; dby[3] = c2 - c3; dby[4] = c3;
            by[4] = (real) 0.25 * dr * c3;
            by[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            by[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            by[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            by[0] = (real) 0.25 * om * c0;
        }
        {
            real dr = t.z - (int) t.z;
            real om = (real) 1.0 - dr;
            real d0 = (real) 0.5 * om * om;
            real d2 = (real) 0.5 * dr * dr;
            real d1 = (real) 1.0 - d0 - d2;
            real c3 = inv3 * dr * d2;
            real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
            real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
            real c0 = inv3 * om * d0;
            dbz0 = -c0; dbz1 = c0 - c1; dbz2 = c1 - c2; dbz3 = c2 - c3; dbz4 = c3;
            bz4 = (real) 0.25 * dr * c3;
            bz3 = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
            bz2 = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
            bz1 = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
            bz0 = (real) 0.25 * om * c0;
        }
        int z0 = gridIndex.z;
        int z1 = z0 + 1; z1 -= (z1 >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        int z2 = z0 + 2; z2 -= (z2 >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        int z3 = z0 + 3; z3 -= (z3 >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        int z4 = z0 + 4; z4 -= (z4 >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        int ybase[5];
        #pragma unroll
        for (int iy = 0; iy < 5; iy++) {
            int y = gridIndex.y + iy;
            y -= (y >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
            ybase[iy] = y * GRID_SIZE_Z;
        }
        real fx = 0, fy = 0, fz = 0;
        #pragma unroll
        for (int ix = 0; ix < 5; ix++) {
            int xbase = gridIndex.x + ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase *= (GRID_SIZE_Y * GRID_SIZE_Z);
            real fx_x = 0, fy_x = 0, fz_x = 0;
            #pragma unroll
            for (int iy = 0; iy < 5; iy++) {
                int xybase = xbase + ybase[iy];
                real g0 = pmeGrid[xybase + z0];
                real g1 = pmeGrid[xybase + z1];
                real g2 = pmeGrid[xybase + z2];
                real g3 = pmeGrid[xybase + z3];
                real g4 = pmeGrid[xybase + z4];
                real sum_g = g0*bz0 + g1*bz1 + g2*bz2 + g3*bz3 + g4*bz4;
                real sum_dg = g0*dbz0 + g1*dbz1 + g2*dbz2 + g3*dbz3 + g4*dbz4;
                fx_x += by[iy] * sum_g;
                fy_x += dby[iy] * sum_g;
                fz_x += by[iy] * sum_dg;
            }
            fx += dbx[ix] * fx_x;
            fy += bx[ix] * fy_x;
            fz += bx[ix] * fz_x;
        }
        real forceX = -q*(fx*GRID_SIZE_X*recipBoxVecX.x);
        real forceY = -q*(fx*GRID_SIZE_X*recipBoxVecY.x+fy*GRID_SIZE_Y*recipBoxVecY.y);
        real forceZ = -q*(fx*GRID_SIZE_X*recipBoxVecZ.x+fy*GRID_SIZE_Y*recipBoxVecZ.y+fz*GRID_SIZE_Z*recipBoxVecZ.z);
#ifdef USE_PME_STREAM
        ATOMIC_ADD(&forceBuffers[atom], (mm_ulong) realToFixedPoint(forceX));
        ATOMIC_ADD(&forceBuffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceY));
        ATOMIC_ADD(&forceBuffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceZ));
#else
        forceBuffers[atom] += (mm_ulong) realToFixedPoint(forceX);
        forceBuffers[atom+PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceY);
        forceBuffers[atom+2*PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceZ);
#endif
    }
#else
    real3 data[PME_ORDER];
    real3 ddata[PME_ORDER];
    const real scale = RECIP((real) (PME_ORDER-1));

    // Process the atoms in spatially sorted order.  This improves cache performance when loading
    // the grid values.

    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        int atom = pmeAtomGridIndex[i].x;
        real3 force = make_real3(0);
        real4 pos = posq[atom];
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);
#ifdef CHARGE_FROM_SIGEPS
        const float2 sigEps = sigmaEpsilon[atom];
        real q = 8*sigEps.x*sigEps.x*sigEps.x*sigEps.y;
#else
        real q = CHARGE*EPSILON_FACTOR;
#endif
        if (q == 0)
            continue;

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real3 dr = make_real3(t.x-(int) t.x, t.y-(int) t.y, t.z-(int) t.z);
        data[PME_ORDER-1] = make_real3(0);
        data[1] = dr;
        data[0] = make_real3(1)-dr;
        for (int j = 3; j < PME_ORDER; j++) {
            real div = RECIP((real) (j-1));
            data[j-1] = div*dr*data[j-2];
            for (int k = 1; k < (j-1); k++)
                data[j-k-1] = div*((dr+make_real3(k))*data[j-k-2] + (make_real3(j-k)-dr)*data[j-k-1]);
            data[0] = div*(make_real3(1)-dr)*data[0];
        }
        ddata[0] = -data[0];
        for (int j = 1; j < PME_ORDER; j++)
            ddata[j] = data[j-1]-data[j];
        data[PME_ORDER-1] = scale*dr*data[PME_ORDER-2];
        for (int j = 1; j < (PME_ORDER-1); j++)
            data[PME_ORDER-j-1] = scale*((dr+make_real3(j))*data[PME_ORDER-j-2] + (make_real3(PME_ORDER-j)-dr)*data[PME_ORDER-j-1]);
        data[0] = scale*(make_real3(1)-dr)*data[0];

        // Compute the force on this atom.

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = gridIndex.x+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real dx = data[ix].x;
            real ddx = ddata[ix].x;

            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = gridIndex.y+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real dy = data[iy].y;
                real ddy = ddata[iy].y;

                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = gridIndex.z+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
                    real gridvalue = pmeGrid[index];
                    force.x += ddx*dy*data[iz].z*gridvalue;
                    force.y += dx*ddy*data[iz].z*gridvalue;
                    force.z += dx*dy*ddata[iz].z*gridvalue;
                }
            }
        }
        real forceX = -q*(force.x*GRID_SIZE_X*recipBoxVecX.x);
        real forceY = -q*(force.x*GRID_SIZE_X*recipBoxVecY.x+force.y*GRID_SIZE_Y*recipBoxVecY.y);
        real forceZ = -q*(force.x*GRID_SIZE_X*recipBoxVecZ.x+force.y*GRID_SIZE_Y*recipBoxVecZ.y+force.z*GRID_SIZE_Z*recipBoxVecZ.z);
#ifdef USE_PME_STREAM
        ATOMIC_ADD(&forceBuffers[atom], (mm_ulong) realToFixedPoint(forceX));
        ATOMIC_ADD(&forceBuffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceY));
        ATOMIC_ADD(&forceBuffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceZ));
#else
        forceBuffers[atom] += (mm_ulong) realToFixedPoint(forceX);
        forceBuffers[atom+PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceY);
        forceBuffers[atom+2*PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceZ);
#endif
    }
#endif
}

KERNEL void gridInterpolateChargeDerivatives(GLOBAL const real4* RESTRICT posq, GLOBAL mm_ulong* RESTRICT derivatives, GLOBAL const real* RESTRICT pmeGrid,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, GLOBAL const int* RESTRICT atomIndices
        ) {
    real3 data[PME_ORDER];
    const real scale = RECIP((real) (PME_ORDER-1));

    for (int i = GLOBAL_ID; i < NUM_INDICES; i += GLOBAL_SIZE) {
        int atom = atomIndices[i];
        real derivative = 0;
        real4 pos = posq[atom];
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int3 gridIndex = make_int3(((int) t.x) % GRID_SIZE_X,
                                   ((int) t.y) % GRID_SIZE_Y,
                                   ((int) t.z) % GRID_SIZE_Z);

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real3 dr = make_real3(t.x-(int) t.x, t.y-(int) t.y, t.z-(int) t.z);
        data[PME_ORDER-1] = make_real3(0);
        data[1] = dr;
        data[0] = make_real3(1)-dr;
        for (int j = 3; j < PME_ORDER; j++) {
            real div = RECIP((real) (j-1));
            data[j-1] = div*dr*data[j-2];
            for (int k = 1; k < (j-1); k++)
                data[j-k-1] = div*((dr+make_real3(k))*data[j-k-2] + (make_real3(j-k)-dr)*data[j-k-1]);
            data[0] = div*(make_real3(1)-dr)*data[0];
        }
        data[PME_ORDER-1] = scale*dr*data[PME_ORDER-2];
        for (int j = 1; j < (PME_ORDER-1); j++)
            data[PME_ORDER-j-1] = scale*((dr+make_real3(j))*data[PME_ORDER-j-2] + (make_real3(PME_ORDER-j)-dr)*data[PME_ORDER-j-1]);
        data[0] = scale*(make_real3(1)-dr)*data[0];

        // Compute the charge derivative on this atom.

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = gridIndex.x+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real dx = data[ix].x;

            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = gridIndex.y+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real dy = data[iy].y;

                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = gridIndex.z+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    derivative += dx*dy*data[iz].z*pmeGrid[ybase + zindex];
                }
            }
        }
        derivative *= EPSILON_FACTOR;
#ifdef USE_PME_STREAM
        ATOMIC_ADD(&derivatives[i], (mm_ulong) realToFixedPoint(derivative));
#else
        derivatives[i] += (mm_ulong) realToFixedPoint(derivative);
#endif
    }
}

KERNEL void addForces(GLOBAL const real4* RESTRICT forces, GLOBAL mm_long* RESTRICT forceBuffers) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        real4 f = forces[atom];
        forceBuffers[atom] += realToFixedPoint(f.x);
        forceBuffers[atom+PADDED_NUM_ATOMS] += realToFixedPoint(f.y);
        forceBuffers[atom+2*PADDED_NUM_ATOMS] += realToFixedPoint(f.z);
    }
}

KERNEL void addEnergy(GLOBAL const mixed* RESTRICT pmeEnergyBuffer, GLOBAL mixed* RESTRICT energyBuffer, int bufferSize) {
    for (int i = GLOBAL_ID; i < bufferSize; i += GLOBAL_SIZE)
        energyBuffer[i] += pmeEnergyBuffer[i];
}

#ifdef USE_BRICK_PME

KERNEL void pmeBrickCount(GLOBAL const real4* RESTRICT posq,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox,
#else
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
#endif
        GLOBAL const real* RESTRICT charges,
        GLOBAL int* RESTRICT brickCounts,
        GLOBAL int2* RESTRICT tempAtomSlot,
        GLOBAL float4* RESTRICT tempAtomDR) {
#ifdef USE_DEVICE_BOX
    real4 periodicBoxSize = deviceBox[0];
    real4 invPeriodicBoxSize = deviceBox[1];
    real4 periodicBoxVecX = deviceBox[2];
    real4 periodicBoxVecY = deviceBox[3];
    real4 periodicBoxVecZ = deviceBox[4];
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
#ifdef __CUDACC__
    const int lane = LOCAL_ID & 31;
    for (int base = (GLOBAL_ID & ~31); base < NUM_ATOMS; base += GLOBAL_SIZE) {
        int atom = base + lane;
        bool active = false;
        int brickId = 0, loc = 0;
        real drx = 0, dry = 0, drz = 0, charge = 0;
        if (atom < NUM_ATOMS) {
            real4 pos = posq[atom];
            charge = (CHARGE)*EPSILON_FACTOR;
            if (charge == 0) {
                tempAtomSlot[atom] = make_int2(-1, 0);
            }
            else {
                active = true;
                APPLY_PERIODIC_TO_POS(pos)
                real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                                     pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                                     pos.z*recipBoxVecZ.z);
                t.x = (t.x-floor(t.x))*GRID_SIZE_X;
                t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
                t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
                int itx = (int) t.x;
                int ity = (int) t.y;
                int itz = (int) t.z;
                drx = t.x - itx;
                dry = t.y - ity;
                drz = t.z - itz;
                int gx = (itx >= GRID_SIZE_X ? 0 : (itx < 0 ? 0 : itx));
                int gy = (ity >= GRID_SIZE_Y ? 0 : (ity < 0 ? 0 : ity));
                int gz = (itz >= GRID_SIZE_Z ? 0 : (itz < 0 ? 0 : itz));
                int lx = gx & 7;
                int ly = gy & 7;
                int lz = gz & 7;
                int bx = gx >> 3;
                int by = gy >> 3;
                int bz = gz >> 3;
                brickId = (bx * BRICK_NY + by) * BRICK_NZ + bz;
                loc = (lx << 6) | (ly << 3) | lz;
            }
        }
        unsigned int activeMask = __ballot_sync(0xffffffff, active);
        if (active) {
            unsigned int peers = __match_any_sync(activeMask, brickId);
            int leader = __ffs(peers) - 1;
            int rank = __popc(peers & ((1u << lane) - 1));
            int baseSlot = 0;
            if (lane == leader)
                baseSlot = ATOMIC_ADD(&brickCounts[brickId], __popc(peers));
            int localSlot = __shfl_sync(peers, baseSlot, leader) + rank;
            tempAtomSlot[atom] = make_int2(brickId, (localSlot << 9) | loc);
            tempAtomDR[atom] = make_float4((float) drx, (float) dry, (float) drz, (float) charge);
        }
    }
#else
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        real4 pos = posq[atom];
        const real charge = (CHARGE)*EPSILON_FACTOR;
        if (charge == 0) {
            tempAtomSlot[atom] = make_int2(-1, 0);
            continue;
        }
        APPLY_PERIODIC_TO_POS(pos)
        real3 t = make_real3(pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x,
                             pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y,
                             pos.z*recipBoxVecZ.z);
        t.x = (t.x-floor(t.x))*GRID_SIZE_X;
        t.y = (t.y-floor(t.y))*GRID_SIZE_Y;
        t.z = (t.z-floor(t.z))*GRID_SIZE_Z;
        int itx = (int) t.x;
        int ity = (int) t.y;
        int itz = (int) t.z;
        real drx = t.x - itx;
        real dry = t.y - ity;
        real drz = t.z - itz;
        int gx = itx % GRID_SIZE_X;
        int gy = ity % GRID_SIZE_Y;
        int gz = itz % GRID_SIZE_Z;
        int lx = gx & 7;
        int ly = gy & 7;
        int lz = gz & 7;
        int bx = gx >> 3;
        int by = gy >> 3;
        int bz = gz >> 3;
        int brickId = (bx * BRICK_NY + by) * BRICK_NZ + bz;
        int localSlot = ATOMIC_ADD(&brickCounts[brickId], 1);
        int loc = (lx << 6) | (ly << 3) | lz;
        tempAtomSlot[atom] = make_int2(brickId, (localSlot << 9) | loc);
        tempAtomDR[atom] = make_float4((float) drx, (float) dry, (float) drz, (float) charge);
    }
#endif
}

KERNEL void pmeBrickPrefixSum(GLOBAL int* RESTRICT brickCounts, GLOBAL int* RESTRICT brickOffsets) {
    LOCAL int warpSums[16];
    const int lane = LOCAL_ID & 31;
    const int warpId = LOCAL_ID >> 5;
    int runningTotal = 0;
    for (int base = 0; base < NUM_BRICKS; base += 512) {
        int idx = base + LOCAL_ID;
        int val = (idx < NUM_BRICKS ? brickCounts[idx] : 0);
        if (idx < NUM_BRICKS)
            brickCounts[idx] = 0;
        int x = val;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int up = __shfl_up_sync(0xffffffff, x, offset);
            if (lane >= offset)
                x += up;
        }
        if (lane == 31)
            warpSums[warpId] = x;
        SYNC_THREADS;
        if (warpId == 0) {
            int ws = (lane < 16 ? warpSums[lane] : 0);
            #pragma unroll
            for (int offset = 1; offset < 16; offset <<= 1) {
                int up = __shfl_up_sync(0xffffffff, ws, offset);
                if (lane >= offset)
                    ws += up;
            }
            if (lane < 16)
                warpSums[lane] = ws;
        }
        SYNC_THREADS;
        int warpPrefix = (warpId > 0 ? warpSums[warpId - 1] : 0);
        int excl = runningTotal + warpPrefix + (x - val);
        if (idx < NUM_BRICKS)
            brickOffsets[idx] = excl;
        runningTotal += warpSums[15];
        SYNC_THREADS;
    }
    if (LOCAL_ID == 0)
        brickOffsets[NUM_BRICKS] = runningTotal;
}

KERNEL void pmeBrickScatter(GLOBAL const int2* RESTRICT tempAtomSlot, GLOBAL const float4* RESTRICT tempAtomDR,
        GLOBAL const int* RESTRICT brickOffsets, GLOBAL int2* RESTRICT brickAtomIdxLoc, GLOBAL float4* RESTRICT brickAtomDR) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        int2 bs = tempAtomSlot[atom];
        if (bs.x < 0)
            continue;
        int localSlot = bs.y >> 9;
        int loc = bs.y & 511;
        int dst = brickOffsets[bs.x] + localSlot;
        brickAtomIdxLoc[dst] = make_int2(atom, loc);
        brickAtomDR[dst] = tempAtomDR[atom];
    }
}

KERNEL void pmeBrickSpreadCharge(GLOBAL int* RESTRICT pmeGrid, GLOBAL const int* RESTRICT brickOffsets,
        GLOBAL const int2* RESTRICT brickAtomIdxLoc, GLOBAL const float4* RESTRICT brickAtomDR) {
    LOCAL int smemGrid[1872];
    LOCAL real sBx[64][5];
    LOCAL real sBy[64][5];
    LOCAL real sBz[64][5];
    LOCAL int sLoc[64];
    LOCAL int sGX[12];
    LOCAL int sGY[12];
    LOCAL int sGZ[12];
    const real inv3 = (real) (1.0 / 3.0);
    for (int b = GROUP_ID; b < NUM_BRICKS; b += NUM_GROUPS) {
        int start = brickOffsets[b];
        int end = brickOffsets[b + 1];
        if (start == end)
            continue;
        for (int idx = LOCAL_ID; idx < 1872; idx += 256)
            smemGrid[idx] = 0;
        int bxIdx = b / (BRICK_NY * BRICK_NZ);
        int brem = b - bxIdx * (BRICK_NY * BRICK_NZ);
        int byIdx = brem / BRICK_NZ;
        int bzIdx = brem - byIdx * BRICK_NZ;
        if (LOCAL_ID < 12) {
            int gx = bxIdx * 8 + LOCAL_ID;
            if (gx >= GRID_SIZE_X) gx -= GRID_SIZE_X;
            sGX[LOCAL_ID] = gx * (GRID_SIZE_Y * GRID_SIZE_Z);
            int gy = byIdx * 8 + LOCAL_ID;
            if (gy >= GRID_SIZE_Y) gy -= GRID_SIZE_Y;
            sGY[LOCAL_ID] = gy * GRID_SIZE_Z;
            int gz = bzIdx * 8 + LOCAL_ID;
            if (gz >= GRID_SIZE_Z) gz -= GRID_SIZE_Z;
            sGZ[LOCAL_ID] = gz;
        }
        SYNC_THREADS;
        for (int base = start; base < end; base += 64) {
            int chunkCount = min(64, end - base);
            if (LOCAL_ID < chunkCount) {
                int p = base + LOCAL_ID;
                sLoc[LOCAL_ID] = brickAtomIdxLoc[p].y;
                float4 drq = brickAtomDR[p];
                {
                    real dr = drq.x;
                    real om = (real) 1.0 - dr;
                    real d0 = (real) 0.5 * om * om;
                    real d2 = (real) 0.5 * dr * dr;
                    real d1 = (real) 1.0 - d0 - d2;
                    real c3 = inv3 * dr * d2;
                    real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                    real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                    real c0 = inv3 * om * d0;
                    sBx[LOCAL_ID][4] = (real) 0.25 * dr * c3;
                    sBx[LOCAL_ID][3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
                    sBx[LOCAL_ID][2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
                    sBx[LOCAL_ID][1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
                    sBx[LOCAL_ID][0] = (real) 0.25 * om * c0;
                }
                {
                    real dr = drq.y;
                    real om = (real) 1.0 - dr;
                    real d0 = (real) 0.5 * om * om;
                    real d2 = (real) 0.5 * dr * dr;
                    real d1 = (real) 1.0 - d0 - d2;
                    real c3 = inv3 * dr * d2;
                    real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                    real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                    real c0 = inv3 * om * d0;
                    sBy[LOCAL_ID][4] = (real) 0.25 * dr * c3;
                    sBy[LOCAL_ID][3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
                    sBy[LOCAL_ID][2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
                    sBy[LOCAL_ID][1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
                    sBy[LOCAL_ID][0] = (real) 0.25 * om * c0;
                }
                {
                    real dr = drq.z;
                    real qscale = drq.w * PME_FIXED_SCALE;
                    real om = (real) 1.0 - dr;
                    real d0 = (real) 0.5 * om * om;
                    real d2 = (real) 0.5 * dr * dr;
                    real d1 = (real) 1.0 - d0 - d2;
                    real c3 = inv3 * dr * d2;
                    real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                    real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                    real c0 = inv3 * om * d0;
                    sBz[LOCAL_ID][4] = ((real) 0.25 * dr * c3) * qscale;
                    sBz[LOCAL_ID][3] = ((real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3)) * qscale;
                    sBz[LOCAL_ID][2] = ((real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2)) * qscale;
                    sBz[LOCAL_ID][1] = ((real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1)) * qscale;
                    sBz[LOCAL_ID][0] = ((real) 0.25 * om * c0) * qscale;
                }
            }
            SYNC_THREADS;
            unsigned int totalTasks = (unsigned int)chunkCount * 25u;
            for (unsigned int task = (unsigned int)LOCAL_ID; task < totalTasks; task += 256u) {
                unsigned int k = (task * 5243u) >> 17;
                unsigned int rem = task - 25u * k;
                unsigned int iy = (rem * 13u) >> 6;
                unsigned int iz = rem - 5u * iy;
                unsigned int loc = (unsigned int)sLoc[k];
                unsigned int lx = loc >> 6;
                unsigned int ly = (loc >> 3) & 7u;
                unsigned int lz = loc & 7u;
                unsigned int gBase = (lx * 12u + (ly + iy)) * 13u + (lz + iz);
                real byz = sBy[k][iy] * sBz[k][iz];
                #pragma unroll
                for (unsigned int ix = 0; ix < 5u; ix++) {
                    int ival = __float2int_rn(byz * sBx[k][ix]);
                    if (ival != 0)
                        ATOMIC_ADD(&smemGrid[gBase + ix * 156u], ival);
                }
            }
            SYNC_THREADS;
        }
        for (unsigned int idx = (unsigned int)LOCAL_ID; idx < 1728u; idx += 256u) {
            unsigned int lx = (idx * 1821u) >> 18;
            unsigned int rem = idx - lx * 144u;
            unsigned int ly = (rem * 2731u) >> 15;
            unsigned int lz = rem - ly * 12u;
            int v = smemGrid[(lx * 12u + ly) * 13u + lz];
            if (v != 0)
                ATOMIC_ADD(&pmeGrid[sGX[lx] + sGY[ly] + sGZ[lz]], v);
        }
        SYNC_THREADS;
    }
}

KERNEL void pmeBrickInterpolateForce(
#ifdef USE_DIRECT_PME_FORCE
        GLOBAL float4* RESTRICT pmeForce,
#else
        GLOBAL mm_ulong* RESTRICT forceBuffers,
#endif
        GLOBAL const real* RESTRICT pmeGrid,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox,
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
#endif
        GLOBAL const int* RESTRICT brickOffsets, GLOBAL const int2* RESTRICT brickAtomIdxLoc, GLOBAL const float4* RESTRICT brickAtomDR) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    LOCAL real smemGrid[1872];
    LOCAL int sGX[12];
    LOCAL int sGY[12];
    LOCAL int sGZ[12];
    const real inv3 = (real) (1.0 / 3.0);
    for (int b = GROUP_ID; b < NUM_BRICKS; b += NUM_GROUPS) {
        int start = brickOffsets[b];
        int end = brickOffsets[b + 1];
        if (start == end)
            continue;
        int bxIdx = b / (BRICK_NY * BRICK_NZ);
        int brem = b - bxIdx * (BRICK_NY * BRICK_NZ);
        int byIdx = brem / BRICK_NZ;
        int bzIdx = brem - byIdx * BRICK_NZ;
        if (LOCAL_ID < 12) {
            int gx = bxIdx * 8 + LOCAL_ID;
            if (gx >= GRID_SIZE_X) gx -= GRID_SIZE_X;
            sGX[LOCAL_ID] = gx * (GRID_SIZE_Y * GRID_SIZE_Z);
            int gy = byIdx * 8 + LOCAL_ID;
            if (gy >= GRID_SIZE_Y) gy -= GRID_SIZE_Y;
            sGY[LOCAL_ID] = gy * GRID_SIZE_Z;
            int gz = bzIdx * 8 + LOCAL_ID;
            if (gz >= GRID_SIZE_Z) gz -= GRID_SIZE_Z;
            sGZ[LOCAL_ID] = gz;
        }
        SYNC_THREADS;
        for (unsigned int idx = (unsigned int)LOCAL_ID; idx < 1728u; idx += 128u) {
            unsigned int lx = (idx * 1821u) >> 18;
            unsigned int rem = idx - lx * 144u;
            unsigned int ly = (rem * 2731u) >> 15;
            unsigned int lz = rem - ly * 12u;
            smemGrid[(lx * 12u + ly) * 13u + lz] = pmeGrid[sGX[lx] + sGY[ly] + sGZ[lz]];
        }
        SYNC_THREADS;
        for (int p = start + LOCAL_ID; p < end; p += 128) {
            int2 idxLoc = brickAtomIdxLoc[p];
            int atom = idxLoc.x;
            int loc = idxLoc.y;
            int lx = loc >> 6;
            int ly = (loc >> 3) & 7;
            int lz = loc & 7;
            float4 drq = brickAtomDR[p];
            real q = drq.w;
            real bx[5], dbx[5], by[5], dby[5], bz0, bz1, bz2, bz3, bz4, dbz0, dbz1, dbz2, dbz3, dbz4;
            {
                real dr = drq.x;
                real om = (real) 1.0 - dr;
                real d0 = (real) 0.5 * om * om;
                real d2 = (real) 0.5 * dr * dr;
                real d1 = (real) 1.0 - d0 - d2;
                real c3 = inv3 * dr * d2;
                real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                real c0 = inv3 * om * d0;
                dbx[0] = -c0; dbx[1] = c0 - c1; dbx[2] = c1 - c2; dbx[3] = c2 - c3; dbx[4] = c3;
                bx[4] = (real) 0.25 * dr * c3;
                bx[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
                bx[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
                bx[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
                bx[0] = (real) 0.25 * om * c0;
            }
            {
                real dr = drq.y;
                real om = (real) 1.0 - dr;
                real d0 = (real) 0.5 * om * om;
                real d2 = (real) 0.5 * dr * dr;
                real d1 = (real) 1.0 - d0 - d2;
                real c3 = inv3 * dr * d2;
                real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                real c0 = inv3 * om * d0;
                dby[0] = -c0; dby[1] = c0 - c1; dby[2] = c1 - c2; dby[3] = c2 - c3; dby[4] = c3;
                by[4] = (real) 0.25 * dr * c3;
                by[3] = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
                by[2] = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
                by[1] = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
                by[0] = (real) 0.25 * om * c0;
            }
            {
                real dr = drq.z;
                real om = (real) 1.0 - dr;
                real d0 = (real) 0.5 * om * om;
                real d2 = (real) 0.5 * dr * dr;
                real d1 = (real) 1.0 - d0 - d2;
                real c3 = inv3 * dr * d2;
                real c2 = inv3 * ((dr + (real) 1.0) * d1 + ((real) 3.0 - dr) * d2);
                real c1 = inv3 * ((dr + (real) 2.0) * d0 + ((real) 2.0 - dr) * d1);
                real c0 = inv3 * om * d0;
                dbz0 = -c0; dbz1 = c0 - c1; dbz2 = c1 - c2; dbz3 = c2 - c3; dbz4 = c3;
                bz4 = (real) 0.25 * dr * c3;
                bz3 = (real) 0.25 * ((dr + (real) 1.0) * c2 + ((real) 4.0 - dr) * c3);
                bz2 = (real) 0.25 * ((dr + (real) 2.0) * c1 + ((real) 3.0 - dr) * c2);
                bz1 = (real) 0.25 * ((dr + (real) 3.0) * c0 + ((real) 2.0 - dr) * c1);
                bz0 = (real) 0.25 * om * c0;
            }
            int gBase = (lx * 12 + ly) * 13 + lz;
            real fx = 0, fy = 0, fz = 0;
            #pragma unroll
            for (int ix = 0; ix < 5; ix++) {
                int xOff = gBase + ix * 156;
                real fx_x = 0, fy_x = 0, fz_x = 0;
                #pragma unroll
                for (int iy = 0; iy < 5; iy++) {
                    int xyOff = xOff + iy * 13;
                    real g0 = smemGrid[xyOff];
                    real g1 = smemGrid[xyOff + 1];
                    real g2 = smemGrid[xyOff + 2];
                    real g3 = smemGrid[xyOff + 3];
                    real g4 = smemGrid[xyOff + 4];
                    real sum_g = g0*bz0 + g1*bz1 + g2*bz2 + g3*bz3 + g4*bz4;
                    real sum_dg = g0*dbz0 + g1*dbz1 + g2*dbz2 + g3*dbz3 + g4*dbz4;
                    fx_x += by[iy] * sum_g;
                    fy_x += dby[iy] * sum_g;
                    fz_x += by[iy] * sum_dg;
                }
                fx += dbx[ix] * fx_x;
                fy += bx[ix] * fy_x;
                fz += bx[ix] * fz_x;
            }
            real forceX = -q*(fx*GRID_SIZE_X*recipBoxVecX.x);
            real forceY = -q*(fx*GRID_SIZE_X*recipBoxVecY.x+fy*GRID_SIZE_Y*recipBoxVecY.y);
            real forceZ = -q*(fx*GRID_SIZE_X*recipBoxVecZ.x+fy*GRID_SIZE_Y*recipBoxVecZ.y+fz*GRID_SIZE_Z*recipBoxVecZ.z);
#ifdef USE_DIRECT_PME_FORCE
            pmeForce[atom] = make_float4((float)forceX, (float)forceY, (float)forceZ, 0.0f);
#elif defined(USE_PME_STREAM)
            ATOMIC_ADD(&forceBuffers[atom], (mm_ulong) realToFixedPoint(forceX));
            ATOMIC_ADD(&forceBuffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceY));
            ATOMIC_ADD(&forceBuffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(forceZ));
#else
            forceBuffers[atom] += (mm_ulong) realToFixedPoint(forceX);
            forceBuffers[atom+PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceY);
            forceBuffers[atom+2*PADDED_NUM_ATOMS] += (mm_ulong) realToFixedPoint(forceZ);
#endif
        }
        SYNC_THREADS;
    }
}

#endif

#ifdef USE_FUSED_PME_FFT

static __device__ __forceinline__ float2 fftAdd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
static __device__ __forceinline__ float2 fftSub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
static __device__ __forceinline__ float2 fftMul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}
static __device__ __forceinline__ float2 fftMulConj(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, a.y * b.y), fmaf(a.y, b.x, -a.x * b.y));
}

template <int R, int SIGN>
struct FftRadix;

template <int SIGN>
struct FftRadix<2, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        float2 a0 = v[0], a1 = v[1];
        v[0] = fftAdd(a0, a1);
        v[1] = fftSub(a0, a1);
    }
};

template <int SIGN>
struct FftRadix<3, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float s3 = (float)SIGN * 0.8660254037844386f;
        float2 a0 = v[0];
        float2 s = fftAdd(v[1], v[2]);
        float2 d = fftSub(v[1], v[2]);
        float2 m1 = make_float2(a0.x - 0.5f * s.x, a0.y - 0.5f * s.y);
        float2 m2 = make_float2(-s3 * d.y, s3 * d.x);
        v[0] = fftAdd(a0, s);
        v[1] = fftAdd(m1, m2);
        v[2] = fftSub(m1, m2);
    }
};

template <int SIGN>
struct FftRadix<4, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float sgn = (float)SIGN;
        float2 t0 = fftAdd(v[0], v[2]);
        float2 t1 = fftSub(v[0], v[2]);
        float2 t2 = fftAdd(v[1], v[3]);
        float2 t3 = fftSub(v[1], v[3]);
        float2 isT3 = make_float2(-sgn * t3.y, sgn * t3.x);
        v[0] = fftAdd(t0, t2);
        v[1] = fftAdd(t1, isT3);
        v[2] = fftSub(t0, t2);
        v[3] = fftSub(t1, isT3);
    }
};

template <int SIGN>
struct FftRadix<5, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float c1 = 0.3090169943749474f, s1 = 0.9510565162951536f;
        const float c2 = -0.8090169943749474f, s2 = 0.5877852522924731f;
        const float sgn = (float)SIGN;
        float2 a0 = v[0];
        float2 t1 = fftAdd(v[1], v[4]);
        float2 t2 = fftAdd(v[2], v[3]);
        float2 t3 = fftSub(v[1], v[4]);
        float2 t4 = fftSub(v[2], v[3]);
        float2 r1 = make_float2(a0.x + c1 * t1.x + c2 * t2.x, a0.y + c1 * t1.y + c2 * t2.y);
        float2 r2 = make_float2(a0.x + c2 * t1.x + c1 * t2.x, a0.y + c2 * t1.y + c1 * t2.y);
        float2 a1 = make_float2(s1 * t3.x + s2 * t4.x, s1 * t3.y + s2 * t4.y);
        float2 a2 = make_float2(s2 * t3.x - s1 * t4.x, s2 * t3.y - s1 * t4.y);
        float2 i1 = make_float2(-sgn * a1.y, sgn * a1.x);
        float2 i2 = make_float2(-sgn * a2.y, sgn * a2.x);
        v[0] = fftAdd(a0, fftAdd(t1, t2));
        v[1] = fftAdd(r1, i1);
        v[2] = fftAdd(r2, i2);
        v[3] = fftSub(r2, i2);
        v[4] = fftSub(r1, i1);
    }
};

template <int SIGN>
struct FftRadix<6, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float sgn = (float)SIGN;
        float2 a[3] = {v[0], v[2], v[4]};
        float2 b[3] = {v[1], v[3], v[5]};
        FftRadix<3, SIGN>::apply(a);
        FftRadix<3, SIGN>::apply(b);
        b[1] = fftMul(b[1], make_float2(0.5f, sgn * 0.8660254037844386f));
        b[2] = fftMul(b[2], make_float2(-0.5f, sgn * 0.8660254037844386f));
        v[0] = fftAdd(a[0], b[0]); v[3] = fftSub(a[0], b[0]);
        v[1] = fftAdd(a[1], b[1]); v[4] = fftSub(a[1], b[1]);
        v[2] = fftAdd(a[2], b[2]); v[5] = fftSub(a[2], b[2]);
    }
};

template <int SIGN>
struct FftRadix<7, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float c1 = 0.6234898018587335f, s1 = 0.7818314824680298f;
        const float c2 = -0.2225209339563144f, s2 = 0.9749279121818236f;
        const float c3 = -0.9009688679024191f, s3 = 0.4338837391175581f;
        const float sgn = (float)SIGN;
        float2 a0 = v[0];
        float2 t1 = fftAdd(v[1], v[6]);
        float2 t2 = fftAdd(v[2], v[5]);
        float2 t3 = fftAdd(v[3], v[4]);
        float2 d1 = fftSub(v[1], v[6]);
        float2 d2 = fftSub(v[2], v[5]);
        float2 d3 = fftSub(v[3], v[4]);
        float2 r1 = make_float2(a0.x + c1 * t1.x + c2 * t2.x + c3 * t3.x, a0.y + c1 * t1.y + c2 * t2.y + c3 * t3.y);
        float2 r2 = make_float2(a0.x + c2 * t1.x + c3 * t2.x + c1 * t3.x, a0.y + c2 * t1.y + c3 * t2.y + c1 * t3.y);
        float2 r3 = make_float2(a0.x + c3 * t1.x + c1 * t2.x + c2 * t3.x, a0.y + c3 * t1.y + c1 * t2.y + c2 * t3.y);
        float2 a1 = make_float2(s1 * d1.x + s2 * d2.x + s3 * d3.x, s1 * d1.y + s2 * d2.y + s3 * d3.y);
        float2 a2 = make_float2(s2 * d1.x - s3 * d2.x - s1 * d3.x, s2 * d1.y - s3 * d2.y - s1 * d3.y);
        float2 a3 = make_float2(s3 * d1.x - s1 * d2.x + s2 * d3.x, s3 * d1.y - s1 * d2.y + s2 * d3.y);
        float2 i1 = make_float2(-sgn * a1.y, sgn * a1.x);
        float2 i2 = make_float2(-sgn * a2.y, sgn * a2.x);
        float2 i3 = make_float2(-sgn * a3.y, sgn * a3.x);
        v[0] = fftAdd(a0, fftAdd(t1, fftAdd(t2, t3)));
        v[1] = fftAdd(r1, i1);
        v[2] = fftAdd(r2, i2);
        v[3] = fftAdd(r3, i3);
        v[4] = fftSub(r3, i3);
        v[5] = fftSub(r2, i2);
        v[6] = fftSub(r1, i1);
    }
};

template <int SIGN>
struct FftRadix<8, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float c8 = 0.7071067811865475f;
        const float sgn = (float)SIGN;
        float2 a[4] = {v[0], v[2], v[4], v[6]};
        float2 b[4] = {v[1], v[3], v[5], v[7]};
        FftRadix<4, SIGN>::apply(a);
        FftRadix<4, SIGN>::apply(b);
        b[1] = fftMul(b[1], make_float2(c8, sgn * c8));
        b[2] = make_float2(-sgn * b[2].y, sgn * b[2].x);
        b[3] = fftMul(b[3], make_float2(-c8, sgn * c8));
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            v[k]     = fftAdd(a[k], b[k]);
            v[k + 4] = fftSub(a[k], b[k]);
        }
    }
};

template <int SIGN>
struct FftRadix<9, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float sgn = (float)SIGN;
        float2 a[3] = {v[0], v[3], v[6]};
        float2 b[3] = {v[1], v[4], v[7]};
        float2 c[3] = {v[2], v[5], v[8]};
        FftRadix<3, SIGN>::apply(a);
        FftRadix<3, SIGN>::apply(b);
        FftRadix<3, SIGN>::apply(c);
        const float2 w1 = make_float2(0.7660444431189780f, sgn * 0.6427876096865393f);
        const float2 w2 = make_float2(0.1736481776669303f, sgn * 0.9848077530122080f);
        const float2 w4 = make_float2(-0.9396926207859084f, sgn * 0.3420201433256687f);
        b[1] = fftMul(b[1], w1);
        b[2] = fftMul(b[2], w2);
        c[1] = fftMul(c[1], w2);
        c[2] = fftMul(c[2], w4);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            float2 t[3] = {a[k], b[k], c[k]};
            FftRadix<3, SIGN>::apply(t);
            v[k]     = t[0];
            v[k + 3] = t[1];
            v[k + 6] = t[2];
        }
    }
};

template <int SIGN>
struct FftRadix<10, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float sgn = (float)SIGN;
        float2 a[5] = {v[0], v[2], v[4], v[6], v[8]};
        float2 b[5] = {v[1], v[3], v[5], v[7], v[9]};
        FftRadix<5, SIGN>::apply(a);
        FftRadix<5, SIGN>::apply(b);
        b[1] = fftMul(b[1], make_float2(0.8090169943749474f, sgn * 0.5877852522924731f));
        b[2] = fftMul(b[2], make_float2(0.3090169943749474f, sgn * 0.9510565162951536f));
        b[3] = fftMul(b[3], make_float2(-0.3090169943749474f, sgn * 0.9510565162951536f));
        b[4] = fftMul(b[4], make_float2(-0.8090169943749474f, sgn * 0.5877852522924731f));
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            v[k]     = fftAdd(a[k], b[k]);
            v[k + 5] = fftSub(a[k], b[k]);
        }
    }
};

template <int SIGN>
struct FftRadix<12, SIGN> {
    static __device__ __forceinline__ void apply(float2* v) {
        const float sgn = (float)SIGN;
        float2 a[4] = {v[0], v[3], v[6], v[9]};
        float2 b[4] = {v[1], v[4], v[7], v[10]};
        float2 c[4] = {v[2], v[5], v[8], v[11]};
        FftRadix<4, SIGN>::apply(a);
        FftRadix<4, SIGN>::apply(b);
        FftRadix<4, SIGN>::apply(c);
        b[1] = fftMul(b[1], make_float2(0.8660254037844386f, sgn * 0.5f));
        b[2] = fftMul(b[2], make_float2(0.5f, sgn * 0.8660254037844386f));
        b[3] = make_float2(-sgn * b[3].y, sgn * b[3].x);
        c[1] = fftMul(c[1], make_float2(0.5f, sgn * 0.8660254037844386f));
        c[2] = fftMul(c[2], make_float2(-0.5f, sgn * 0.8660254037844386f));
        c[3] = make_float2(-c[3].x, -c[3].y);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 t[3] = {a[k], b[k], c[k]};
            FftRadix<3, SIGN>::apply(t);
            v[k]     = t[0];
            v[k + 4] = t[1];
            v[k + 8] = t[2];
        }
    }
};

template <int R0, int R1, int SIGN>
static __device__ __forceinline__ void fft2StageInPlaceBatch(
        float2* basePtr, int baseRow, int numRows, int rowStride, int elemStride,
        const float2* __restrict__ sTwNeg, int lane) {
    const int M = (R0 > R1 ? R0 : R1);
    const int P = 32 / M;
    const int subRow = lane / M;
    const int subLane = lane - subRow * M;
    const int row = baseRow + subRow;
    const bool validRow = (subRow < P && row < numRows);
    float2* ptr = validRow ? (basePtr + row * rowStride) : basePtr;

    float2 v0[R0];
    if (validRow && subLane < R1) {
        #pragma unroll
        for (int p = 0; p < R0; p++)
            v0[p] = ptr[(subLane + p * R1) * elemStride];
        FftRadix<R0, SIGN>::apply(v0);
    }
    __syncwarp();
    if (validRow && subLane < R1) {
        #pragma unroll
        for (int u = 0; u < R0; u++)
            ptr[(u + R0 * subLane) * elemStride] = v0[u];
    }
    __syncwarp();

    float2 v1[R1];
    if (validRow && subLane < R0) {
        v1[0] = ptr[subLane * elemStride];
        #pragma unroll
        for (int p = 1; p < R1; p++) {
            float2 val = ptr[(subLane + p * R0) * elemStride];
            if (subLane != 0) {
                float2 w = sTwNeg[subLane * p];
                val = (SIGN < 0 ? fftMul(val, w) : fftMulConj(val, w));
            }
            v1[p] = val;
        }
        FftRadix<R1, SIGN>::apply(v1);
    }
    __syncwarp();
    if (validRow && subLane < R0) {
        #pragma unroll
        for (int u = 0; u < R1; u++)
            ptr[(subLane + R0 * u) * elemStride] = v1[u];
    }
    __syncwarp();
}

KERNEL void pmeFftZForward(GLOBAL const int* RESTRICT pmeGrid1, GLOBAL float2* RESTRICT pmeGrid2) {
    const int M = GRID_SIZE_Z / 2;
    const int totalPencils = GRID_SIZE_X * GRID_SIZE_Y;
    const int P_ZH = 32 / (FFT_ZH_R0 > FFT_ZH_R1 ? FFT_ZH_R0 : FFT_ZH_R1);
    __shared__ float2 sZ[16][GRID_SIZE_Z / 2 + 1];
    __shared__ float2 sOut[GRID_SIZE_Z / 2 + 1][17];
    __shared__ float2 sTwHalf[GRID_SIZE_Z / 2];
    __shared__ float2 sTwZH[GRID_SIZE_Z / 2];
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (tid < M) {
        float s1, c1, s2, c2;
        __sincosf(-3.14159265358979323846f * (float)tid / (float)M, &s1, &c1);
        sTwHalf[tid] = make_float2(c1, s1);
        __sincosf(-6.2831853071795864769f * (float)tid / (float)M, &s2, &c2);
        sTwZH[tid] = make_float2(c2, s2);
    }
    __syncthreads();
    const int2* grid1Vec = reinterpret_cast<const int2*>(pmeGrid1);
    for (int pencilBase = blockIdx.x * 16; pencilBase < totalPencils; pencilBase += gridDim.x * 16) {
        int numPencils = min(16, totalPencils - pencilBase);
        int totalElems = numPencils * M;
        for (int idx = tid; idx < totalElems; idx += 128) {
            int p = idx / M;
            int n = idx - p * M;
            int2 v = grid1Vec[(pencilBase + p) * M + n];
            sZ[p][n] = make_float2((float)v.x * PME_INV_FIXED_SCALE, (float)v.y * PME_INV_FIXED_SCALE);
        }
        __syncthreads();
        for (int pBase = warpId * P_ZH; pBase < numPencils; pBase += 4 * P_ZH) {
            fft2StageInPlaceBatch<FFT_ZH_R0, FFT_ZH_R1, -1>(&sZ[0][0], pBase, numPencils, M + 1, 1, sTwZH, lane);
            int pEnd = min(pBase + P_ZH, numPencils);
            for (int p = pBase; p < pEnd; p++) {
                const float2* Z = sZ[p];
                if (lane == 0) {
                    float2 z0 = Z[0];
                    sOut[0][p] = make_float2(z0.x + z0.y, 0.0f);
                    sOut[M][p] = make_float2(z0.x - z0.y, 0.0f);
                }
                for (int k = lane + 1; k < M; k += 32) {
                    float2 A = Z[k];
                    float2 B = Z[M - k];
                    B.y = -B.y;
                    float2 E = make_float2(0.5f * (A.x + B.x), 0.5f * (A.y + B.y));
                    float2 O = make_float2(0.5f * (A.y - B.y), -0.5f * (A.x - B.x));
                    sOut[k][p] = fftAdd(E, fftMul(sTwHalf[k], O));
                }
                __syncwarp();
            }
        }
        __syncthreads();
        const int outElems = (M + 1) * 16;
        for (int idx = tid; idx < outElems; idx += 128) {
            int kz = idx >> 4;
            int p = idx & 15;
            if (p < numPencils)
                pmeGrid2[kz * totalPencils + pencilBase + p] = sOut[kz][p];
        }
        __syncthreads();
    }
}

KERNEL void pmeFftZInverse(GLOBAL const float2* RESTRICT pmeGrid2, GLOBAL float* RESTRICT pmeGrid1) {
    const int M = GRID_SIZE_Z / 2;
    const int totalPencils = GRID_SIZE_X * GRID_SIZE_Y;
    const int P_ZH = 32 / (FFT_ZH_R0 > FFT_ZH_R1 ? FFT_ZH_R0 : FFT_ZH_R1);
    __shared__ float2 sZ[16][GRID_SIZE_Z / 2 + 1];
    __shared__ float2 sOut[GRID_SIZE_Z / 2 + 1][17];
    __shared__ float2 sTwHalf[GRID_SIZE_Z / 2];
    __shared__ float2 sTwZH[GRID_SIZE_Z / 2];
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (tid < M) {
        float s1, c1, s2, c2;
        __sincosf(3.14159265358979323846f * (float)tid / (float)M, &s1, &c1);
        sTwHalf[tid] = make_float2(c1, s1);
        __sincosf(-6.2831853071795864769f * (float)tid / (float)M, &s2, &c2);
        sTwZH[tid] = make_float2(c2, s2);
    }
    __syncthreads();
    float2* grid1Vec = reinterpret_cast<float2*>(pmeGrid1);
    for (int pencilBase = blockIdx.x * 16; pencilBase < totalPencils; pencilBase += gridDim.x * 16) {
        int numPencils = min(16, totalPencils - pencilBase);
        const int inElems = (M + 1) * 16;
        for (int idx = tid; idx < inElems; idx += 128) {
            int kz = idx >> 4;
            int p = idx & 15;
            if (p < numPencils)
                sOut[kz][p] = pmeGrid2[kz * totalPencils + pencilBase + p];
        }
        __syncthreads();
        for (int pBase = warpId * P_ZH; pBase < numPencils; pBase += 4 * P_ZH) {
            int pEnd = min(pBase + P_ZH, numPencils);
            for (int p = pBase; p < pEnd; p++) {
                float2* dstZ = sZ[p];
                if (lane == 0) {
                    float x0 = sOut[0][p].x;
                    float xM = sOut[M][p].x;
                    dstZ[0] = make_float2(x0 + xM, x0 - xM);
                }
                for (int k = lane + 1; k < M; k += 32) {
                    float2 A = sOut[k][p];
                    float2 B = sOut[M - k][p];
                    B.y = -B.y;
                    float2 E2 = make_float2(A.x + B.x, A.y + B.y);
                    float2 D  = make_float2(A.x - B.x, A.y - B.y);
                    float2 O2 = fftMul(sTwHalf[k], D);
                    dstZ[k] = make_float2(E2.x - O2.y, E2.y + O2.x);
                }
                __syncwarp();
            }
            fft2StageInPlaceBatch<FFT_ZH_R0, FFT_ZH_R1, 1>(&sZ[0][0], pBase, numPencils, M + 1, 1, sTwZH, lane);
        }
        __syncthreads();
        int totalElems = numPencils * M;
        for (int idx = tid; idx < totalElems; idx += 128) {
            int p = idx / M;
            int n = idx - p * M;
            grid1Vec[(pencilBase + p) * M + n] = sZ[p][n];
        }
        __syncthreads();
    }
}

template <bool DO_FORCE, bool DO_ENERGY>
static __device__ __forceinline__ void pmeFftXYBody(
        GLOBAL float2* RESTRICT pmeGrid2,
        GLOBAL mixed* RESTRICT energyBuffer, int energyBufferSize,
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    extern __shared__ float2 dynSmem[];
    float2* sGrid = dynSmem;
    __shared__ float2 sTwX[GRID_SIZE_X];
    __shared__ float2 sTwY[GRID_SIZE_Y];
    __shared__ real sModX[GRID_SIZE_X];
    __shared__ real sModY[GRID_SIZE_Y];
    __shared__ mixed sEnergy[FFT_XY_BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int numWarps = FFT_XY_BLOCK_SIZE >> 5;
    const int P_Y = 32 / (FFT_Y_R0 > FFT_Y_R1 ? FFT_Y_R0 : FFT_Y_R1);
    const int M_X = (FFT_X_R0 > FFT_X_R1 ? FFT_X_R0 : FFT_X_R1);
    const int P_X = 32 / M_X;
    const int subCol = lane / M_X;
    const int subLaneX = lane - subCol * M_X;
    const int kz = blockIdx.x;
    if (kz > GRID_SIZE_Z / 2)
        return;
    if (tid < GRID_SIZE_X) {
        sModX[tid] = pmeBsplineModuliX[tid];
        float s, c;
        __sincosf(-6.2831853071795864769f * (float)tid / (float)GRID_SIZE_X, &s, &c);
        sTwX[tid] = make_float2(c, s);
    }
    if (tid < GRID_SIZE_Y) {
        sModY[tid] = pmeBsplineModuliY[tid];
        float s, c;
        __sincosf(-6.2831853071795864769f * (float)tid / (float)GRID_SIZE_Y, &s, &c);
        sTwY[tid] = make_float2(c, s);
    }
    const real bz = pmeBsplineModuliZ[kz];
    const int sliceElems = GRID_SIZE_X * GRID_SIZE_Y;
    float2* slicePtr = pmeGrid2 + kz * sliceElems;
    for (int idx = tid; idx < sliceElems; idx += FFT_XY_BLOCK_SIZE) {
        int ix = idx / GRID_SIZE_Y;
        int iy = idx - ix * GRID_SIZE_Y;
        sGrid[ix * FFT_NY_PAD + iy] = slicePtr[idx];
    }
    __syncthreads();

    // Forward 1D FFT along Y (in-place, P_Y rows per warp).
    for (int ixBase = warpId * P_Y; ixBase < GRID_SIZE_X; ixBase += numWarps * P_Y)
        fft2StageInPlaceBatch<FFT_Y_R0, FFT_Y_R1, -1>(sGrid, ixBase, GRID_SIZE_X, FFT_NY_PAD, 1, sTwY, lane);
    __syncthreads();

    // Fused Forward 1D FFT along X + in-register Reciprocal Convolution + Inverse 1D FFT along X.
    const real recipScaleFactor = RECIP(M_PI) * recipBoxVecX.x * recipBoxVecY.y * recipBoxVecZ.z;
    const int mz = (kz < (GRID_SIZE_Z + 1) / 2) ? kz : (kz - GRID_SIZE_Z);
    const real weight = (kz == 0 || ((GRID_SIZE_Z & 1) == 0 && kz == GRID_SIZE_Z / 2)) ? (real)0.5f : (real)1.0f;
    mixed threadEnergy = 0;

    for (int kyBase = warpId * P_X; kyBase < GRID_SIZE_Y; kyBase += numWarps * P_X) {
        const int ky = kyBase + subCol;
        const bool validCol = (subCol < P_X && ky < GRID_SIZE_Y);
        float2* colPtr = validCol ? (sGrid + ky) : sGrid;

        // X-Forward Stage 0
        {
            float2 vx0[FFT_X_R0];
            if (validCol && subLaneX < FFT_X_R1) {
                #pragma unroll
                for (int p = 0; p < FFT_X_R0; p++)
                    vx0[p] = colPtr[(subLaneX + p * FFT_X_R1) * FFT_NY_PAD];
                FftRadix<FFT_X_R0, -1>::apply(vx0);
            }
            __syncwarp();
            if (validCol && subLaneX < FFT_X_R1) {
                #pragma unroll
                for (int u = 0; u < FFT_X_R0; u++)
                    colPtr[(u + FFT_X_R0 * subLaneX) * FFT_NY_PAD] = vx0[u];
            }
            __syncwarp();
        }

        // X-Forward Stage 1 + in-register Reciprocal Convolution + Inverse X Stage 0!
        {
            float2 vx1[FFT_X_R1];
            if (validCol && subLaneX < FFT_X_R0) {
                vx1[0] = colPtr[subLaneX * FFT_NY_PAD];
                #pragma unroll
                for (int p = 1; p < FFT_X_R1; p++) {
                    float2 val = colPtr[(subLaneX + p * FFT_X_R0) * FFT_NY_PAD];
                    if (subLaneX != 0)
                        val = fftMul(val, sTwX[subLaneX * p]);
                    vx1[p] = val;
                }
                FftRadix<FFT_X_R1, -1>::apply(vx1);

                int my = (ky < (GRID_SIZE_Y + 1) / 2) ? ky : (ky - GRID_SIZE_Y);
                real bybz = sModY[ky] * bz;
                real mhyBase = my * recipBoxVecY.y;
                real mhzBase = my * recipBoxVecZ.y + mz * recipBoxVecZ.z;
                #pragma unroll
                for (int u = 0; u < FFT_X_R1; u++) {
                    int kx = subLaneX + FFT_X_R0 * u;
                    float2 v = vx1[u];
                    if (kx != 0 || ky != 0 || kz != 0) {
                        int mx = (kx < (GRID_SIZE_X + 1) / 2) ? kx : (kx - GRID_SIZE_X);
                        real mhx = mx * recipBoxVecX.x;
                        real mhy = mx * recipBoxVecY.x + mhyBase;
                        real mhz = mx * recipBoxVecZ.x + mhzBase;
                        real m2 = mhx * mhx + mhy * mhy + mhz * mhz;
                        real bprod = sModX[kx] * bybz;
#ifdef __CUDACC__
                        real eterm = __fdividef(recipScaleFactor * EXP(-RECIP_EXP_FACTOR * m2), m2 * bprod);
#else
                        real eterm = recipScaleFactor * EXP(-RECIP_EXP_FACTOR * m2) / (m2 * bprod);
#endif
                        if (DO_ENERGY) {
                            real eWeight = weight * eterm;
                            if (kz > 0 && 2 * kz < GRID_SIZE_Z && (2 * kx == GRID_SIZE_X || 2 * ky == GRID_SIZE_Y)) {
                                int kx2 = (kx == 0 ? 0 : GRID_SIZE_X - kx);
                                int ky2 = (ky == 0 ? 0 : GRID_SIZE_Y - ky);
                                int mx2 = (kx2 < (GRID_SIZE_X + 1) / 2) ? kx2 : (kx2 - GRID_SIZE_X);
                                int my2 = (ky2 < (GRID_SIZE_Y + 1) / 2) ? ky2 : (ky2 - GRID_SIZE_Y);
                                int mz2 = -kz;
                                real mhx2 = mx2 * recipBoxVecX.x;
                                real mhy2 = mx2 * recipBoxVecY.x + my2 * recipBoxVecY.y;
                                real mhz2 = mx2 * recipBoxVecZ.x + my2 * recipBoxVecZ.y + mz2 * recipBoxVecZ.z;
                                real m2_2 = mhx2 * mhx2 + mhy2 * mhy2 + mhz2 * mhz2;
                                real eterm2 = recipScaleFactor * EXP(-RECIP_EXP_FACTOR * m2_2) / (m2_2 * bprod);
                                eWeight = (real)0.5f * (eterm + eterm2);
                            }
                            threadEnergy += (mixed)eWeight * (mixed)(v.x * v.x + v.y * v.y);
                        }
                        if (DO_FORCE)
                            vx1[u] = make_float2(v.x * eterm, v.y * eterm);
                    }
                    else if (DO_FORCE) {
                        vx1[u] = make_float2(0.0f, 0.0f);
                    }
                }
                if (DO_FORCE) {
                    // Inverse X Stage 0 (radix FFT_X_R1) + inverse twiddle ALL IN REGISTERS!
                    FftRadix<FFT_X_R1, 1>::apply(vx1);
                    if (subLaneX != 0) {
                        #pragma unroll
                        for (int n1 = 1; n1 < FFT_X_R1; n1++)
                            vx1[n1] = fftMulConj(vx1[n1], sTwX[subLaneX * n1]);
                    }
                }
            }
            if (DO_FORCE) {
                __syncwarp();
                if (validCol && subLaneX < FFT_X_R0) {
                    #pragma unroll
                    for (int n1 = 0; n1 < FFT_X_R1; n1++)
                        colPtr[(n1 + FFT_X_R1 * subLaneX) * FFT_NY_PAD] = vx1[n1];
                }
                __syncwarp();
            }
            else {
                __syncwarp();
            }
        }
        if (DO_FORCE) {
            // Inverse X Stage 1 (radix FFT_X_R0)
            float2 vx0[FFT_X_R0];
            if (validCol && subLaneX < FFT_X_R1) {
                #pragma unroll
                for (int k0 = 0; k0 < FFT_X_R0; k0++)
                    vx0[k0] = colPtr[(subLaneX + FFT_X_R1 * k0) * FFT_NY_PAD];
                FftRadix<FFT_X_R0, 1>::apply(vx0);
            }
            __syncwarp();
            if (validCol && subLaneX < FFT_X_R1) {
                #pragma unroll
                for (int n0 = 0; n0 < FFT_X_R0; n0++)
                    colPtr[(subLaneX + FFT_X_R1 * n0) * FFT_NY_PAD] = vx0[n0];
            }
            __syncwarp();
        }
    }

    if (DO_FORCE) {
        __syncthreads();
        // Inverse 1D FFT along Y
        for (int ixBase = warpId * P_Y; ixBase < GRID_SIZE_X; ixBase += numWarps * P_Y)
            fft2StageInPlaceBatch<FFT_Y_R0, FFT_Y_R1, 1>(sGrid, ixBase, GRID_SIZE_X, FFT_NY_PAD, 1, sTwY, lane);
        __syncthreads();
        for (int idx = tid; idx < sliceElems; idx += FFT_XY_BLOCK_SIZE) {
            int ix = idx / GRID_SIZE_Y;
            int iy = idx - ix * GRID_SIZE_Y;
            slicePtr[idx] = sGrid[ix * FFT_NY_PAD + iy];
        }
    }

    if (DO_ENERGY) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            threadEnergy += __shfl_xor_sync(0xffffffff, threadEnergy, off);
        if (lane == 0)
            sEnergy[warpId] = threadEnergy;
        __syncthreads();
        if (warpId == 0) {
            mixed e = (lane < numWarps ? sEnergy[lane] : (mixed)0);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                e += __shfl_xor_sync(0xffffffff, e, off);
            if (lane == 0) {
#if defined(USE_PME_STREAM) && !defined(USE_LJPME)
                energyBuffer[kz] = e;
#else
                energyBuffer[kz] += e;
#endif
            }
        }
#if defined(USE_PME_STREAM) && !defined(USE_LJPME)
        if (kz == 0) {
            for (int idx = (GRID_SIZE_Z / 2 + 1) + tid; idx < energyBufferSize; idx += FFT_XY_BLOCK_SIZE)
                energyBuffer[idx] = 0;
        }
#endif
    }
}

KERNEL
#ifdef __CUDACC__
__launch_bounds__(FFT_XY_BLOCK_SIZE, 1)
#endif
void pmeFftXYConvInvForce(int smemBytes, GLOBAL float2* RESTRICT pmeGrid2,
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#endif
        ) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    pmeFftXYBody<true, false>(pmeGrid2, NULL, 0, pmeBsplineModuliX, pmeBsplineModuliY, pmeBsplineModuliZ, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
}

KERNEL
#ifdef __CUDACC__
__launch_bounds__(FFT_XY_BLOCK_SIZE, 1)
#endif
void pmeFftXYConvInvEnergy(int smemBytes, GLOBAL float2* RESTRICT pmeGrid2,
        GLOBAL mixed* RESTRICT energyBuffer, int energyBufferSize,
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#endif
        ) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    pmeFftXYBody<true, true>(pmeGrid2, energyBuffer, energyBufferSize, pmeBsplineModuliX, pmeBsplineModuliY, pmeBsplineModuliZ, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
}

KERNEL
#ifdef __CUDACC__
__launch_bounds__(FFT_XY_BLOCK_SIZE, 1)
#endif
void pmeFftXYEnergyOnly(int smemBytes, GLOBAL float2* RESTRICT pmeGrid2,
        GLOBAL mixed* RESTRICT energyBuffer, int energyBufferSize,
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#ifdef USE_DEVICE_BOX
        GLOBAL const real4* RESTRICT deviceBox
#else
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#endif
        ) {
#ifdef USE_DEVICE_BOX
    real4 recipBoxVecX = deviceBox[5];
    real4 recipBoxVecY = deviceBox[6];
    real4 recipBoxVecZ = deviceBox[7];
#endif
    pmeFftXYBody<false, true>(pmeGrid2, energyBuffer, energyBufferSize, pmeBsplineModuliX, pmeBsplineModuliY, pmeBsplineModuliZ, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
}

#endif
