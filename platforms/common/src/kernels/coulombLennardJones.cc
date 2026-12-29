{
#if USE_EWALD
#if defined(USE_EWALD_RATIONAL) && !DO_LJPME && !defined(USE_DOUBLE_PRECISION)
    unsigned int includeInteraction = (!isExcluded && r2 < CUTOFF_SQUARED);
    real invR2 = invR*invR;
#if HAS_COULOMB
    real er2 = includeInteraction ? r2 : (real)1.0f;
    real er4 = er2*er2;
#ifdef USE_EWALD_RATIONAL_P3Q4
    real gP = (EWALD_GP0 + er2*EWALD_GP1) + er4*(EWALD_GP2 + er2*EWALD_GP3);
    real gQ = (1.0f + er2*EWALD_GQ1) + er4*((EWALD_GQ2 + er2*EWALD_GQ3) + er4*EWALD_GQ4);
#else
    real gP = (EWALD_GP0 + er2*EWALD_GP1) + er4*((EWALD_GP2 + er2*EWALD_GP3) + er4*EWALD_GP4);
    real gQ = (1.0f + er2*EWALD_GQ1) + er4*((EWALD_GQ2 + er2*EWALD_GQ3) + er4*(EWALD_GQ4 + er2*EWALD_GQ5));
#endif
    real gVal = __fdividef(gP, gQ);
    real qq = CHARGE1*CHARGE2;
    real coulombDEdR = qq*(ONE_4PI_EPS0*invR*invR2 - gVal);
#ifdef INCLUDE_ENERGY
#ifdef __CUDACC__
    real coulombEnergy = ONE_4PI_EPS0*qq*invR*erfcf(EWALD_ALPHA*r);
#else
    real alphaR = EWALD_ALPHA*r;
    real expAlphaRSqr = EXP(-(EWALD_ALPHA*EWALD_ALPHA)*r2);
    real t = RECIP(1.0f+0.3275911f*alphaR);
    real erfcAlphaR = (0.254829592f+(-0.284496736f+(1.421413741f+(-1.453152027f+1.061405429f*t)*t)*t)*t)*t*expAlphaRSqr;
    real coulombEnergy = ONE_4PI_EPS0*qq*invR*erfcAlphaR;
#endif
#endif
#else
    real coulombDEdR = 0.0f;
#ifdef INCLUDE_ENERGY
    real coulombEnergy = 0.0f;
#endif
#endif
#if HAS_LENNARD_JONES && !defined(SKIP_LJ_INTERACTION)
    real sig = SIGMA_EPSILON1.x + SIGMA_EPSILON2.x;
    real sig2 = invR*sig;
    sig2 *= sig2;
    real sig6 = sig2*sig2*sig2;
    real eps = SIGMA_EPSILON1.y*SIGMA_EPSILON2.y;
    real epssig6 = sig6*eps;
    real ljForce = epssig6*(12.0f*sig6 - 6.0f);
#if defined(INCLUDE_ENERGY) || USE_LJ_SWITCH
    real ljE = epssig6*(sig6 - 1.0f);
#endif
    #if USE_LJ_SWITCH
    if (r > LJ_SWITCH_CUTOFF) {
        real x = r-LJ_SWITCH_CUTOFF;
        real switchValue = 1+x*x*x*(LJ_SWITCH_C3+x*(LJ_SWITCH_C4+x*LJ_SWITCH_C5));
        real switchDeriv = x*x*(3*LJ_SWITCH_C3+x*(4*LJ_SWITCH_C4+x*5*LJ_SWITCH_C5));
        ljForce = ljForce*switchValue - ljE*switchDeriv*r;
        ljE *= switchValue;
    }
    #endif
#ifdef INCLUDE_ENERGY
    tempEnergy += includeInteraction ? (ljE + coulombEnergy) : 0.0f;
#endif
    dEdR += includeInteraction ? (ljForce*invR2 + coulombDEdR) : 0.0f;
#else
#ifdef INCLUDE_ENERGY
    tempEnergy += includeInteraction ? coulombEnergy : 0.0f;
#endif
    dEdR += includeInteraction ? coulombDEdR : 0.0f;
#endif
#elif defined(USE_EWALD_FORCE_LUT) && !DO_LJPME && !defined(USE_DOUBLE_PRECISION)
    unsigned int includeInteraction = (!isExcluded && r2 < CUTOFF_SQUARED);
    real invR2 = invR*invR;
#if HAS_COULOMB
    real lutPos = r2 * EWALD_LUT_SCALE;
    int lutIdx = min(63, (int)lutPos);
    real lutT = lutPos - (real)lutIdx;
    float4 gC = sEwaldG[lutIdx];
    real gVal = gC.x + lutT*(gC.y + lutT*(gC.z + lutT*gC.w));
    real qq = CHARGE1*CHARGE2;
    real coulombDEdR = qq*(ONE_4PI_EPS0*invR*invR2 - gVal);
#ifdef INCLUDE_ENERGY
#ifdef __CUDACC__
    real coulombEnergy = ONE_4PI_EPS0*qq*invR*erfcf(EWALD_ALPHA*r);
#else
    real alphaR = EWALD_ALPHA*r;
    real expAlphaRSqr = EXP(-(EWALD_ALPHA*EWALD_ALPHA)*r2);
    real t = RECIP(1.0f+0.3275911f*alphaR);
    real erfcAlphaR = (0.254829592f+(-0.284496736f+(1.421413741f+(-1.453152027f+1.061405429f*t)*t)*t)*t)*t*expAlphaRSqr;
    real coulombEnergy = ONE_4PI_EPS0*qq*invR*erfcAlphaR;
#endif
#endif
#else
    real coulombDEdR = 0.0f;
#ifdef INCLUDE_ENERGY
    real coulombEnergy = 0.0f;
#endif
#endif
    real ljForce = 0.0f;
#ifdef INCLUDE_ENERGY
    real ljEnergy = 0.0f;
#endif
#if HAS_LENNARD_JONES && !defined(SKIP_LJ_INTERACTION)
    real sig = SIGMA_EPSILON1.x + SIGMA_EPSILON2.x;
    real sig2 = invR*sig;
    sig2 *= sig2;
    real sig6 = sig2*sig2*sig2;
    real eps = SIGMA_EPSILON1.y*SIGMA_EPSILON2.y;
    real epssig6 = sig6*eps;
    ljForce = epssig6*(12.0f*sig6 - 6.0f);
#if defined(INCLUDE_ENERGY) || USE_LJ_SWITCH
    real ljE = epssig6*(sig6 - 1.0f);
#endif
    #if USE_LJ_SWITCH
    if (r > LJ_SWITCH_CUTOFF) {
        real x = r-LJ_SWITCH_CUTOFF;
        real switchValue = 1+x*x*x*(LJ_SWITCH_C3+x*(LJ_SWITCH_C4+x*LJ_SWITCH_C5));
        real switchDeriv = x*x*(3*LJ_SWITCH_C3+x*(4*LJ_SWITCH_C4+x*5*LJ_SWITCH_C5));
        ljForce = ljForce*switchValue - ljE*switchDeriv*r;
        ljE *= switchValue;
    }
    #endif
#ifdef INCLUDE_ENERGY
    ljEnergy = ljE;
#endif
#endif
#ifdef INCLUDE_ENERGY
    tempEnergy += includeInteraction ? (ljEnergy + coulombEnergy) : 0.0f;
#endif
    dEdR += includeInteraction ? (ljForce*invR2 + coulombDEdR) : 0.0f;
#else
    unsigned int includeInteraction = (!isExcluded && r2 < CUTOFF_SQUARED);
    const real alphaR = EWALD_ALPHA*r;
    const real expAlphaRSqr = EXP(-(EWALD_ALPHA*EWALD_ALPHA)*r2);
#if HAS_COULOMB
    const real prefactor = ONE_4PI_EPS0*CHARGE1*CHARGE2*invR;
#else
    const real prefactor = 0.0f;
#endif

#ifdef USE_DOUBLE_PRECISION
    const real erfcAlphaR = erfc(alphaR);
    const real ewaldForceFactor = erfcAlphaR + alphaR*expAlphaRSqr*TWO_OVER_SQRT_PI;
#else
    // This approximation for erfc is from Abramowitz and Stegun (1964) p. 299.  They cite the following as
    // the original source: C. Hastings, Jr., Approximations for Digital Computers (1955).  It has a maximum
    // error of 1.5e-7.

    const real t = RECIP(1.0f+0.3275911f*alphaR);
    const real erfcPoly = (0.254829592f+(-0.284496736f+(1.421413741f+(-1.453152027f+1.061405429f*t)*t)*t)*t)*t;
    const real erfcAlphaR = erfcPoly*expAlphaRSqr;
    const real ewaldForceFactor = (erfcPoly + alphaR*TWO_OVER_SQRT_PI)*expAlphaRSqr;
#endif
    real tempForce = 0.0f;
#if HAS_LENNARD_JONES
    real sig = SIGMA_EPSILON1.x + SIGMA_EPSILON2.x;
    real sig2 = invR*sig;
    sig2 *= sig2;
    real sig6 = sig2*sig2*sig2;
    real eps = SIGMA_EPSILON1.y*SIGMA_EPSILON2.y;
    real epssig6 = sig6*eps;
    tempForce = epssig6*(12.0f*sig6 - 6.0f);
    real ljEnergy = epssig6*(sig6 - 1.0f);
    #if USE_LJ_SWITCH
    if (r > LJ_SWITCH_CUTOFF) {
        real x = r-LJ_SWITCH_CUTOFF;
        real switchValue = 1+x*x*x*(LJ_SWITCH_C3+x*(LJ_SWITCH_C4+x*LJ_SWITCH_C5));
        real switchDeriv = x*x*(3*LJ_SWITCH_C3+x*(4*LJ_SWITCH_C4+x*5*LJ_SWITCH_C5));
        tempForce = tempForce*switchValue - ljEnergy*switchDeriv*r;
        ljEnergy *= switchValue;
    }
    #endif
#if DO_LJPME
    // The multiplicative term to correct for the multiplicative terms that are always
    // present in reciprocal space.
    const real dispersionAlphaR = EWALD_DISPERSION_ALPHA*r;
    const real dar2 = dispersionAlphaR*dispersionAlphaR;
    const real dar4 = dar2*dar2;
    const real dar6 = dar4*dar2;
    const real invR2 = invR*invR;
    const real expDar2 = EXP(-dar2);
    const float2 sigExpProd = SIGMA_EPSILON1*SIGMA_EPSILON2;
    const real c6 = 64*sigExpProd.x*sigExpProd.x*sigExpProd.x*sigExpProd.y;
    const real coef = invR2*invR2*invR2*c6;
    const real eprefac = 1.0f + dar2 + 0.5f*dar4;
    const real dprefac = eprefac + dar6/6.0f;
    // The multiplicative grid term
    ljEnergy += coef*(1.0f - expDar2*eprefac);
    tempForce += 6.0f*coef*(1.0f - expDar2*dprefac);
    // The potential shift accounts for the step at the cutoff introduced by the
    // transition from additive to multiplicative combintion rules and is only
    // needed for the real (not excluded) terms.  By addin these terms to ljEnergy
    // instead of tempEnergy here, the includeInteraction mask is correctly applied.
    sig2 = sig*sig;
    sig6 = sig2*sig2*sig2*INVCUT6;
    epssig6 = eps*sig6;
    // The additive part of the potential shift
    ljEnergy += epssig6*(1.0f - sig6);
    // The multiplicative part of the potential shift
    ljEnergy += MULTSHIFT6*c6;
#endif
    tempForce += prefactor*ewaldForceFactor;
    tempEnergy += includeInteraction ? ljEnergy + prefactor*erfcAlphaR : 0;
#else
    tempForce = prefactor*ewaldForceFactor;
    tempEnergy += includeInteraction ? prefactor*erfcAlphaR : 0;
#endif
    dEdR += includeInteraction ? tempForce*invR*invR : 0;
#endif
#else
#ifdef USE_CUTOFF
    unsigned int includeInteraction = (!isExcluded && r2 < CUTOFF_SQUARED);
#else
    unsigned int includeInteraction = (!isExcluded);
#endif
    real tempForce = 0.0f;
#if HAS_LENNARD_JONES
    real sig = SIGMA_EPSILON1.x + SIGMA_EPSILON2.x;
    real sig2 = invR*sig;
    sig2 *= sig2;
    real sig6 = sig2*sig2*sig2;
    real epssig6 = sig6*(SIGMA_EPSILON1.y*SIGMA_EPSILON2.y);
    tempForce = epssig6*(12.0f*sig6 - 6.0f);
    real ljEnergy = includeInteraction ? epssig6*(sig6 - 1) : 0;
    #if USE_LJ_SWITCH
    if (r > LJ_SWITCH_CUTOFF) {
        real x = r-LJ_SWITCH_CUTOFF;
        real switchValue = 1+x*x*x*(LJ_SWITCH_C3+x*(LJ_SWITCH_C4+x*LJ_SWITCH_C5));
        real switchDeriv = x*x*(3*LJ_SWITCH_C3+x*(4*LJ_SWITCH_C4+x*5*LJ_SWITCH_C5));
        tempForce = tempForce*switchValue - ljEnergy*switchDeriv*r;
        ljEnergy *= switchValue;
    }
    #endif
    tempEnergy += ljEnergy;
#endif
#if HAS_COULOMB
  #ifdef USE_CUTOFF
    const real prefactor = ONE_4PI_EPS0*CHARGE1*CHARGE2;
    tempForce += prefactor*(invR - 2.0f*REACTION_FIELD_K*r2);
    tempEnergy += includeInteraction ? prefactor*(invR + REACTION_FIELD_K*r2 - REACTION_FIELD_C) : 0;
  #else
    const real prefactor = ONE_4PI_EPS0*CHARGE1*CHARGE2*invR;
    tempForce += prefactor;
    tempEnergy += includeInteraction ? prefactor : 0;
  #endif
#endif
    dEdR += includeInteraction ? tempForce*invR*invR : 0;
#endif
}
