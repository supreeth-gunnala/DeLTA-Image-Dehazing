# Multi-Dataset Audit Report

| Dataset | Role | Split | Available | Hazy | Clear | Matched | Missing Clear | Missing Hazy | Errors | Notes |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| RESIDE-6K | primary_train_val_test | train | True | 6000 | 6000 | 6000 | 0 | 0 | 0 | hazy_modes={'RGB': 6000}; top_sizes={'400x400': 6000} |
| RESIDE-6K | primary_train_val_test | test | True | 1000 | 1000 | 1000 | 0 | 0 | 0 | hazy_modes={'RGB': 1000}; top_sizes={'620x460': 500, '548x412': 273, '548x408': 71, '548x732': 47, '548x308': 15} |
| Haze1k_thin | external_eval | train | True | 320 | 320 | 320 | 0 | 0 | 0 | hazy_modes={'RGB': 320}; top_sizes={'512x512': 320} |
| Haze1k_thin | external_eval | val | True | 35 | 35 | 35 | 0 | 0 | 0 | hazy_modes={'RGB': 35}; top_sizes={'512x512': 35} |
| Haze1k_thin | external_eval | test | True | 45 | 45 | 45 | 0 | 0 | 0 | hazy_modes={'RGB': 45}; top_sizes={'512x512': 45} |
| Haze1k_moderate | external_eval | train | True | 320 | 318 | 318 | 2 | 0 | 0 | unmatched_hazy=['265.png', '271.png']; hazy_modes={'RGB': 318}; top_sizes={'512x512': 318} |
| Haze1k_moderate | external_eval | val | True | 35 | 35 | 35 | 0 | 0 | 0 | hazy_modes={'RGB': 35}; top_sizes={'512x512': 35} |
| Haze1k_moderate | external_eval | test | True | 45 | 45 | 45 | 0 | 0 | 0 | hazy_modes={'RGB': 45}; top_sizes={'512x512': 45} |
| Haze1k_thick | external_eval | train | True | 320 | 320 | 320 | 0 | 0 | 0 | hazy_modes={'RGB': 320}; top_sizes={'512x512': 320} |
| Haze1k_thick | external_eval | val | True | 35 | 35 | 35 | 0 | 0 | 0 | hazy_modes={'RGB': 35}; top_sizes={'512x512': 35} |
| Haze1k_thick | external_eval | test | True | 45 | 45 | 45 | 0 | 0 | 0 | hazy_modes={'RGB': 45}; top_sizes={'512x512': 45} |
| NH-HAZE | external_eval | N/A | False | 0 | 0 | 0 | 0 | 0 | 0 | Not found at data\raw\NH-HAZE |
