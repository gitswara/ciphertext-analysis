import matplotlib.pyplot as plt
import numpy as np

models = ['C1_LogReg', 'C2_RF', 'C3_HGB', 'C4_Stacking', 'C5_MLP']
acc    = [0.8515, 0.8533, 0.8558, 0.8548, 0.8527]
std    = [0.0029, 0.0028, 0.0025, 0.0031, 0.0035]

fig, ax = plt.subplots(figsize=(10, 4))
y = np.arange(len(models))
ax.barh(y, acc, xerr=std, align='center', capsize=5,
        color='#71a5b2', alpha=0.85)

for i, (a, s) in enumerate(zip(acc, std)):
    ax.text(a + s + 0.0005, i, f'{a:.4f} ±{s:.4f}',
            va='center', fontsize=9)

ax.set_yticks(y)
ax.set_yticklabels(models)
ax.set_xlim(0.82, 0.875)
ax.set_xlabel('Test Accuracy')
ax.axvline(0.8278, color='gray', linestyle='--', 
           label='Leierzopf et al. (2021) — 82.78%')
ax.legend()
plt.tight_layout()
plt.savefig('results/figures/classical_with_errorbars.png', dpi=150)
print("Saved.")