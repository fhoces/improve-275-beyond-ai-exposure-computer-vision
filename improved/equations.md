# Equations as printed, read from the page images of the scored working paper (2024 version, 45 pages)
Checked against the text of the version of 27 April 2026 (same equations and constants, except the bare-bones case, which the
2026 version drops). Printed page numbers; those of the 2026 version are in brackets, and there the PDF page is one higher.

| Equation | Page | As printed |
|---|---|---|
| Economic advantage | 4 [6] | E_ij^M = T_j AND (C_ij^M < C_ij^H) |
| Share at risk | 4 [6] | F_{I,J} = sum_i sum_j E_ij^M * C_ij^H / C_ij^H (the words above it say: compensation of the feasible tasks over the total compensation of all tasks J) |
| Machine cost | 8 [7] | C_ij^M = C^eng,imp + C_j^data + C_j^train + sum_{t=0}^{L-1} ( (C^eng,m + C_j^data,retrain * K) / (1+d)^t + (C_ij^run + C_j^retrain * K) / ((1+d)(1+m))^t ) |
| Data cost | 8 [30] | C_j^data = f(a_j, e_j, b_j) * p_j^data |
| Data need | 8 [30, footnote 20] | f = 10 ^ ( (log10(1-a_j) + 0.81 - 0.61 * log2(1/e_j)/9.94 - 0.62 * b_j) / (-0.12) ) |
| Training cost | 9 [31] | C_j^train = f * 2 * #Connections * 3 * #Epochs / (GPU FLOPs/h) * p^GPUh / U |
| Running cost | 10 [31] | C_ij^run = p^GPUh / U * 40 * 50 * v_j * n_ij |
| Bare-bones cost | 11 | C^M = C^eng,imp,bb + sum_{t=0}^{L-1} C^eng,m,bb / (1+d)^t |
| Human cost | 11 [32] | C_ij^H = sum_{t=0}^{L-1} w_ij * r * v_j * n_ij / (1+d)^t |
| Workers | 12 [32] | n_ij = size_i * occ_ij |
| Task weight | 36 [35] | v_j = (Phi_Y(j) / q_Y(j)) / sum over O*NET tasks Q of the occupation of Phi_Q |
| Occupation fraction | 37 [36] | occ_ij = 1 / (10 * lambda_i^(1/4)) |

Constants (all printed): d = 0.05, m = 0.22, L = 5, p^GPUh = 0.34, U = 0.85, 4 TFLOPS GPU, 1.44e8 connections, 50 epochs,
C^eng,imp = 1,765,000, C^eng,m = 242,840, bare-bones 165,000 and 122,840 (2024 only), r = 1.449, firm-size growth 1.07,
K = one retraining a year (2024 only, Table 2, p. 14).
Not printed: the size of retraining (the paper says "comparable" to training).
