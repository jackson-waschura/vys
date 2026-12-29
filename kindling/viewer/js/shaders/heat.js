// The colours of the temperature map, once: the legend prints them and the globe lays them on. Indigo frost, silk at freezing point, madder heat.
// The scale goes as far as any planet does: the hottest place in the recordings has 46 degrees, the coldest -62.
export const HEAT = [[-65, [.10, .13, .29]], [-30, [.21, .31, .52]], [0, [.55, .68, .76]], [0, [.94, .86, .70]], [20, [.91, .66, .36]], [32, [.80, .38, .20]], [42, [.60, .15, .15]], [50, [.40, .06, .17]]];         // degrees C, colour; at freezing point it leaps
export const COLDEST = HEAT[0][0], SPAN = HEAT[HEAT.length - 1][0] - COLDEST;
export const heatAt = t => {
  const n = HEAT.length; if (t <= HEAT[0][0]) return HEAT[0][1]; for (let i = 1; i < n; i++) { const [a, p] = HEAT[i - 1], [b, q] = HEAT[i]; if (t < b) return p.map((v, k) => v + (q[k] - v) * (t - a) / (b - a)); } return HEAT[n - 1][1];
};
/** The colours of the map of water in the soil, straw to deep green, never those of the sea: share of what the soil can hold, colour. */
export const WET = [[0, [.93, .82, .55]], [.33, [.79, .78, .42]], [.66, [.42, .62, .30]], [1, [.12, .49, .31]]];
export const heatCss = c => `rgb(${c.map(v => Math.round(v * 255)).join(' ')})`;
