// The time of year, for leaves that turn. How warm it is does not tell: spring is as cool as autumn. So this goes by where the planet stands on
// its way round the sun, as the simulation has it (week 0 of a year: spring in the north), and by which side of the equator a place lies on.
const WARMEST = .34;                              // share of the year after which the north is at its warmest on average: measured in recordings, a tenth of a year behind the sun
/** -1 (spring in the north) .. 1 (autumn there) in the given week. */
export const fallOf = (step, causes) => { const year = 52 * (causes?.year_scale || 1); return Math.sin(2 * Math.PI * (step / year - WARMEST)); };
/** Uniforms for SEASON_GLSL. The value is worked out when it is asked for, so nobody has to keep it up to date. */
/** The same as an angle, 0 when the north is at its warmest: for crops, which have a time to sow and a time to reap. */
export const phaseOf = (step, causes) => { const y = step / (52 * (causes?.year_scale || 1)) - WARMEST; return 2 * Math.PI * (y - Math.floor(y)); };
export const PHASE_GLSL = 'uniform float uPhase;';
export const seasonOf = ctx => ctx.season ||= { uPhase: { get value() { const d = ctx.data; return phaseOf(d.step0 + (ctx.view.t || 0) * d.stepsPerFrame, d.manifest.causes); } }, uFall: { get value() { const d = ctx.data; return fallOf(d.step0 + (ctx.view.t || 0) * d.stepsPerFrame, d.manifest.causes); } } };
/** As falling() below: z of the direction of the place. */
export const falling = (z, fall) => { const x = Math.min(1, Math.max(0, fall * Math.min(1, Math.max(-1, z * 5)) / .5)); return x * x * (3 - 2 * x); };
/** float falling(float z): 0 while a place grows warmer, 1 while it cools down; z: of its direction. At the equator there is no autumn. */
export const SEASON_GLSL = 'uniform float uFall; float falling(float z) { return smoothstep(0., .5, uFall * clamp(z * 5., -1., 1.)); }';
