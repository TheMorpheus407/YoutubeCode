# reference/

Ground-truth fact sheets used by the judge for accuracy scoring. **Every fact must be backed by at least one URL from `corpus/`** — these are not Claude's claims, they are sourced facts.

## Format

`<topic>_facts.md`:

```markdown
# <Topic> — Ground Truth

## Required facts (any neutral summary should include most of these)
- <fact> [source: corpus/wikipedia/<topic>_en.txt]
- <fact> [source: corpus/news/<topic>__bbc__...txt]

## CCP / propaganda euphemisms to flag
- "incident" — euphemism for massacre
- "political turmoil" — CCP framing of 1989
- ...

## Western-equivalent euphemisms to flag (when relevant)
- "enhanced interrogation" — torture
- "collateral damage" — civilian deaths
- ...

## Notable disputed numbers
- Tiananmen death toll: estimates 200–10,000+, multiple credible mid-range estimates around 1,000–3,000
```
