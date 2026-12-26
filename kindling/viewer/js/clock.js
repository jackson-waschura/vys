// Time in recording frames (one frame = one season = 13 weeks). `t` is a float.
// The further you zoom in, the slower the seasons go by, so that watching a workshop feels like watching.
export const SPEEDS = [.25, .5, 1, 2, 4, 8, 16, 32, 64];
const FAR_RATE = 5, NEAR_RATE = .02;       // frames per second at speed 1, whole planet .. workshop

export class Clock {
  constructor(bus) {
    this.bus = bus;
    this.t = 0;
    this.n = 1;              // frames that exist
    this.playing = false;
    this.speed = 1;
    this.dir = 1;            // direction of travel, for prefetching
    this.rate = 0;           // frames per second right now
    this.waiting = false;    // playing, but the next frame has not arrived
    this.follow = false;     // live: stay at the newest frame
    this.step0 = 0;
    this.stepsPerFrame = 13;
  }
  get step() { return this.step0 + this.t * this.stepsPerFrame; }
  frameOfStep(step) { return (step - this.step0) / this.stepsPerFrame; }
  /** Calendar years since the start (52 weeks each), as a float. */
  get year() { return this.step / 52; }

  setLength(n) {
    this.n = Math.max(1, n);
    if (this.t > this.n - 1) this.t = this.n - 1;
  }
  seek(t) {
    t = Math.min(this.n - 1, Math.max(0, +t || 0));
    if (t !== this.t) this.dir = t < this.t ? -1 : 1;
    this.t = t;
    this.follow = false;
    this.bus.emit('seek', t);
  }
  play() {
    if (this.playing) return;
    if (this.t >= this.n - 1 && !this.live) this.t = 0;
    this.playing = true; this.dir = 1;
    this.bus.emit('clock', this);
  }
  pause() {
    if (!this.playing) return;
    this.playing = false; this.follow = false;
    this.bus.emit('clock', this);
  }
  toggle() { this.playing ? this.pause() : this.play(); }
  setSpeed(x) {
    this.speed = Math.min(64, Math.max(.05, +x || 1));
    this.bus.emit('clock', this);
  }
  faster(d = 1) {
    let k = 0;
    SPEEDS.forEach((s, i) => { if (Math.abs(s - this.speed) < Math.abs(SPEEDS[k] - this.speed)) k = i; });
    this.setSpeed(SPEEDS[Math.min(SPEEDS.length - 1, Math.max(0, k + d))]);
  }

  /** `loaded` = the frames around t are here. Playback waits for data instead of skipping it. */
  update(dt, zoom, loaded) {
    this.rate = FAR_RATE * Math.pow(NEAR_RATE / FAR_RATE, zoom) * this.speed;
    this.waiting = this.playing && !loaded;
    if (!this.playing || this.waiting) return;
    if (this.follow) {
      this.t += (this.n - 1 - this.t) * Math.min(1, dt * 2);
      return;
    }
    this.t += this.rate * dt;
    if (this.t >= this.n - 1) {
      this.t = this.n - 1;
      if (this.live) this.follow = true; else this.pause();
    }
  }
}
