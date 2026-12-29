const float4 exclusionParams = PARAMS[index];
real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);
#if USE_PERIODIC
    APPLY_PERIODIC_TO_DELTA(delta)
#endif
const real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
#if !defined(USE_DOUBLE_PRECISION) && !DO_LJPME
const real u = (EWALD_ALPHA*EWALD_ALPHA)*r2;
if (u < 2.0f) {
    real gF = -1.10569639e-5f;
    gF = gF*u + 0.000166788745f;
    gF = gF*u - 0.0013808512f;
    gF = gF*u + 0.00848943926f;
    gF = gF*u - 0.041762667f;
    gF = gF*u + 0.161189856f;
    gF = gF*u - 0.45135099f;
    gF = gF*u + 0.752252768f;
    real gE = -6.34623071e-6f;
    gE = gE*u + 9.68309703e-5f;
    gE = gE*u - 0.00081778487f;
    gE = gE*u + 0.00519079566f;
    gE = gE*u - 0.0268497369f;
    gE = gE*u + 0.112833875f;
    gE = gE*u - 0.376126007f;
    gE = gE*u + 1.12837916f;
    energy -= exclusionParams.x*EWALD_ALPHA*gE;
    delta *= -exclusionParams.x*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)*gF;
}
else {
    const real r = SQRT(r2);
    const real invR = RECIP(r);
    const real alphaR = EWALD_ALPHA*r;
    const real expAlphaRSqr = EXP(-alphaR*alphaR);
    const real erfAlphaR = ERF(alphaR);
    const real prefactor = exclusionParams.x*invR;
    const real tempForce = -prefactor*(erfAlphaR-alphaR*expAlphaRSqr*TWO_OVER_SQRT_PI);
    energy -= prefactor*erfAlphaR;
    delta *= tempForce*invR*invR;
}
real3 force1 = -delta;
real3 force2 = delta;
#else
const real r = SQRT(r2);
const real invR = RECIP(r);
const real alphaR = EWALD_ALPHA*r;
const real expAlphaRSqr = EXP(-alphaR*alphaR);
real tempForce = 0.0f;
if (alphaR > 1e-6f) {
    const real erfAlphaR = ERF(alphaR);
    const real prefactor = exclusionParams.x*invR;
    tempForce = -prefactor*(erfAlphaR-alphaR*expAlphaRSqr*TWO_OVER_SQRT_PI);
    energy -= prefactor*erfAlphaR;
}
else {
    energy -= TWO_OVER_SQRT_PI*EWALD_ALPHA*exclusionParams.x;
}
#if DO_LJPME
const real dispersionAlphaR = EWALD_DISPERSION_ALPHA*r;
const real dar2 = dispersionAlphaR*dispersionAlphaR;
const real dar4 = dar2*dar2;
const real dar6 = dar4*dar2;
const real invR2 = invR*invR;
const real expDar2 = EXP(-dar2);
const real c6 = 64*exclusionParams.y*exclusionParams.y*exclusionParams.y*exclusionParams.z;
const real coef = invR2*invR2*invR2*c6;
const real eprefac = 1.0f + dar2 + 0.5f*dar4;
const real dprefac = eprefac + dar6/6.0f;
energy += coef*(1.0f - expDar2*eprefac);
tempForce += 6.0f*coef*(1.0f - expDar2*dprefac);
#endif
if (r > 0)
    delta *= tempForce*invR*invR;
real3 force1 = -delta;
real3 force2 = delta;
#endif

