"""People: bodies, families, skills and journeys.

    init(w, cfg, g) -> w                 3-6 founding bands
    step(w, cfg, g, key) -> w            one week of living, dying, being born, learning and moving

For other systems
    kill(w, died, cause="violence")      end lives safely (leaders, heads, `sites.pop` all stay right)
    on_death(w, died)                    only the pointer repair, for rows already marked dead
    died_now(w)                          [Q] bool: died this step; their row still holds rank, leader, temper, site
    death_of(ppl)                        (step, cause) kept in a dead row until it is reused; cause indexes CAUSES
    food_need(w)                         [S] adult-equivalents to feed this week
    vigour(w)                            [Q] 0..1 bodily capacity to work from age and health
    labour(w)                            [S, N_JOBS] recompute after changing `ppl.job`
    share_knowhow(w, cfg, key)           -> know, pupil, design, teacher: one week of teaching machines at every site
    livability(w, g)                     [C] how good a cell looks to a band on foot today, 0..1
    women(uid), age_years(w), seg_best(...)
"""
from .bodies import CAUSES, age_years, food_need, kill, labour, on_death, vigour, women
from .graves import death_of, died_now
from .learning import share_knowhow
from .journeys import livability
from .life import init, step
from .tools import seg_best
