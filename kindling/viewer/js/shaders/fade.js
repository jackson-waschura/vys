// How solid things come and go: they thin out point by point, since only what is see-through could fade like paint, and see-through
// things would have to be sorted. Where the picture keeps several samples a pixel (all phones do) most of it is done by leaving out
// samples, which looks like a veil, and only the rest by leaving out pixels, which alone would look like a sieve.
export const FADE_GLSL = /* glsl */`
/** For a thing that is there to the share t: the opacity to write, or nothing at all here. */
float thinned(float t) {
  if (t > .996) return 1.; float n = fract(52.9829 * fract(dot(floor(gl_FragCoord.xy), vec2(.06711, .00584)))), steps = 1.;
#ifdef SOFT
  steps = float(SOFT);
#endif
  t = (floor(t * steps) + step(n + 1e-4, fract(t * steps))) / steps; if (t <= 0.) discard; return t;
}`;
/** Give a material whose shader ends with that opacity as many steps as this screen has samples. */
export function soften(renderer, material) {
  const gl = renderer.getContext?.(), n = Math.min(4, +gl?.getParameter?.(gl.SAMPLES) || 0);
  if (n > 1) { material.defines = { ...material.defines, SOFT: n }; material.alphaToCoverage = true; } return material;
}
