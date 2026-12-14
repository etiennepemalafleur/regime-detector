# Regime Detector

Fits a **Gaussian hidden Markov model** (Baum-Welch EM, multi-start) to a monthly
macro/market series, decodes the most-likely regime path (Viterbi), and shades
history by inferred regime — with NBER recessions overlaid for validation and the
estimated transition matrix shown.

Live: https://etiennepemalafleur.github.io/regime-detector/

- **Series**: S&P 500 monthly returns and the VIX (both from Yahoo). The build also
  pulls FRED macro series (industrial production, unemployment, the 2s10s spread,
  Baa credit spread) when FRED is reachable — they're skipped gracefully otherwise.
- **Everything runs in the browser** — no key, no network calls on the page.

## Validation
`validate.py` is a stdlib reference implementation (identical log-space Baum-Welch +
Viterbi). The in-browser numbers match it exactly — e.g. S&P 500, K=2: log-lik
−1415.49, state means 0.62 / 1.13, state vols 5.27 / 2.36.

```bash
python3 validate.py   # requires only the stdlib + a built index.html
```

Regimes are statistical, not labels. Educational — not investment advice.
