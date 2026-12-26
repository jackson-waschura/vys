// How sharp and how rich the picture may be, from how pictures arrive. No page and no graphics in here, so that a made-up
// phone can test it (tests/viewer_pace.mjs).
//
// Three rules keep it from being a nuisance itself:
//   One long picture is an accident (something loaded), not a slow chip: only a share of late pictures counts.
//   When our own scripts are what is late, fewer pixels do not help; then the richness goes down at once.
//   A level that failed is tried again after a minute, then two, four, eight; and richness, which rebuilds things, only
//   ever goes up while nobody is touching the page and nothing moves.
export const SCALES = [.5, .6, .72, .85, 1];
const N = 48, ON_TIME = 23.5, OURS = 14;               // pictures looked at; ms between pictures that count as late; ms of script

export class Governor {
  /** most: the highest quality it may choose by itself */
  constructor({ quality = 0, most = 2 } = {}) {
    this.quality = quality; this.most = most; this.scale = SCALES.length - 1;
    this.kind = new Uint8Array(N);                      // 0 on time, 1 the chip was late, 2 we were
    this.at = 0; this.chip = 0; this.ours = 0;          // how many of each are in the ring
    this.since = 0; this.good = 0;
    this.failed = new Map();                            // level -> {until, times}
  }
  static level(q, s) { return q * 10 + s; }
  reset() { this.kind.fill(0); this.at = this.chip = this.ours = this.since = this.good = 0; }
  /** Start again, after the quality was changed by hand or from outside. */
  set(quality) { this.quality = quality; this.scale = SCALES.length - 1; this.reset(); }
  forget() { this.failed.clear(); this.reset(); }

  fell(level, now) {
    const f = this.failed.get(level) || { times: 0 }; f.until = now + 60000 * 2 ** Math.min(f.times, 3); f.times++; this.failed.set(level, f);
  }
  may(level, now) { for (const [l, f] of this.failed) if (level >= l && now < f.until) return false; return true; }

  /** One picture: ms since the last one, ms of our own work in it, whether nothing is going on, the clock, and the time
   *  the chip needed if that is known. Returns null, or 'scale' or 'quality' when that has just been changed. */
  tell(gap, work, quiet, now, gpu = 0) {
    if (gap > 250) { this.reset(); return null; }         // a hidden page, or a load; nothing to learn
    const late = gap > ON_TIME, k = late ? work > OURS ? 2 : 1 : 0, old = this.kind[this.at];
    if (old === 1) this.chip--; else if (old === 2) this.ours--;
    if (k === 1) this.chip++; else if (k === 2) this.ours++;
    this.kind[this.at] = k; this.at = (this.at + 1) % N;
    this.since++; this.good = late ? Math.max(0, this.good - 60) : this.good + 1;
    if (this.since < N) return null;
    if (this.chip > N * .35) {
      this.fell(Governor.level(this.quality, this.scale), now);
      if (this.scale > 0) { this.scale = Math.max(0, this.scale - (this.chip > N * .85 && gap > 40 ? 2 : 1)); this.reset(); return 'scale'; }
      if (this.quality > 0) { this.quality--; this.scale = SCALES.length - 2; this.reset(); return 'quality'; }
      this.reset(); return null;
    }
    if (this.ours > N * .35 && this.quality > 0) {
      for (let s = 0; s < SCALES.length; s++) this.fell(Governor.level(this.quality, s), now);
      this.quality--; this.reset(); return 'quality';
    }
    if (this.good < 240 || gpu > 11) return null;
    if (this.scale < SCALES.length - 1) {
      if (!this.may(Governor.level(this.quality, this.scale + 1), now)) return null;
      this.scale++; this.reset(); return 'scale';
    }
    if (quiet && this.quality < this.most && !(gpu > 7) && this.may(Governor.level(this.quality + 1, 0), now)) {
      this.quality++; this.reset(); return 'quality';
    }
    return null;
  }
}

/** Milliseconds the graphics chip needed for a picture, where the browser tells (many phones do not). */
export class ChipClock {
  constructor(gl) { this.gl = gl; this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2'); this.ms = 0; this.q = null; this.open = false; this.n = 0; }
  begin() {
    const { gl, ext } = this; if (!ext) return;
    if (this.q) {
      if (!gl.getQueryParameter(this.q, gl.QUERY_RESULT_AVAILABLE)) return;
      const ms = gl.getQueryParameter(this.q, gl.QUERY_RESULT) / 1e6;
      if (!gl.getParameter(ext.GPU_DISJOINT_EXT) && ms > 0 && ms < 1000) this.ms = this.ms ? this.ms * .7 + ms * .3 : ms;
      gl.deleteQuery(this.q); this.q = null;
    }
    if (++this.n % 12) return;
    this.q = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, this.q); this.open = true;
  }
  end() { if (this.open) { this.gl.endQuery(this.ext.TIME_ELAPSED_EXT); this.open = false; } }
}

const STRIDES = [1, 4, 8, 16, 32, 64, 128, 256];
/** How many recorded frames apart the two we draw between should be when time runs at `rate` frames a second. Each pair
 *  then stays for about a fifth of a second, however fast time flies; whole years apart, so that the seasons do not flicker. */
export function strideFor(rate) { const s = rate * .19; for (const k of STRIDES) if (k >= s) return k; return 256; }
/** Do two terrains have the same hills, whatever their rivers? */
export function sameGround(a, b) {
  if (a === b) return true;
  const x = a.height, y = b.height; if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] - y[i] > 10 || y[i] - x[i] > 10) return false;
  return true;
}
