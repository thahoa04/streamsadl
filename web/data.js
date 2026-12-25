window.STREAMSADL_DATA = {
  "bench1": {
    "benchmark": "Bench 1: INTACT#19 Pre-BN Mean-Drift & Eval Collapse",
    "device": "mps",
    "seeds": [
      0,
      1,
      2,
      3,
      4
    ],
    "elapsed_sec": 68.94,
    "summary": {
      "bn_no_sadl": {
        "bn_drift_sd_mean": 0.618,
        "bn_drift_sd_std": 0.135,
        "raw_sr_mean": 98.13,
        "raw_sr_std": 2.78,
        "recal_sr_mean": 99.73,
        "recal_sr_std": 0.53,
        "eval_crash_pp_mean": 1.6,
        "rankme_h_mean": 15.56,
        "dead_dims_h_mean": 0.0,
        "mean_norm_h_mean": 0.9933
      },
      "bn_vanilla_sadl": {
        "bn_drift_sd_mean": 0.089,
        "bn_drift_sd_std": 0.012,
        "raw_sr_mean": 99.87,
        "raw_sr_std": 0.27,
        "recal_sr_mean": 99.73,
        "recal_sr_std": 0.53,
        "eval_crash_pp_mean": -0.13,
        "rankme_h_mean": 46.23,
        "dead_dims_h_mean": 0.0,
        "mean_norm_h_mean": 0.1643
      },
      "gauge_locked_streamsadl": {
        "bn_drift_sd_mean": 0.0,
        "bn_drift_sd_std": 0.0,
        "raw_sr_mean": 99.73,
        "raw_sr_std": 0.33,
        "recal_sr_mean": 99.73,
        "recal_sr_std": 0.33,
        "eval_crash_pp_mean": 0.0,
        "rankme_h_mean": 57.27,
        "dead_dims_h_mean": 0.0,
        "mean_norm_h_mean": 0.2011
      }
    },
    "runs": [
      {
        "seed": 0,
        "method": "bn_no_sadl",
        "bn_drift_sd": 0.6087,
        "raw_success_rate": 98.67,
        "recal_success_rate": 98.67,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0348,
        "recal_final_dist": 0.0163,
        "pred_mse_raw": 0.17733,
        "rankme_h": 16.85,
        "rankme_z": 7.14,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.9938,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 9.4069
          },
          {
            "step": 40,
            "bn_drift_sd": 7.3741
          },
          {
            "step": 60,
            "bn_drift_sd": 5.8967
          },
          {
            "step": 80,
            "bn_drift_sd": 3.3338
          },
          {
            "step": 100,
            "bn_drift_sd": 1.2245
          },
          {
            "step": 120,
            "bn_drift_sd": 0.8385
          },
          {
            "step": 128,
            "bn_drift_sd": 0.6068
          }
        ]
      },
      {
        "seed": 1,
        "method": "bn_no_sadl",
        "bn_drift_sd": 0.8665,
        "raw_success_rate": 99.33,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.67,
        "raw_final_dist": 0.0314,
        "recal_final_dist": 0.0062,
        "pred_mse_raw": 0.07964,
        "rankme_h": 16.43,
        "rankme_z": 7.38,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.9819,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 8.9625
          },
          {
            "step": 40,
            "bn_drift_sd": 10.6481
          },
          {
            "step": 60,
            "bn_drift_sd": 7.9219
          },
          {
            "step": 80,
            "bn_drift_sd": 3.1731
          },
          {
            "step": 100,
            "bn_drift_sd": 2.0467
          },
          {
            "step": 120,
            "bn_drift_sd": 0.9327
          },
          {
            "step": 128,
            "bn_drift_sd": 0.8822
          }
        ]
      },
      {
        "seed": 2,
        "method": "bn_no_sadl",
        "bn_drift_sd": 0.4593,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0167,
        "recal_final_dist": 0.0111,
        "pred_mse_raw": 0.03184,
        "rankme_h": 14.86,
        "rankme_z": 7.9,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.9947,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 11.9154
          },
          {
            "step": 40,
            "bn_drift_sd": 7.4154
          },
          {
            "step": 60,
            "bn_drift_sd": 2.1108
          },
          {
            "step": 80,
            "bn_drift_sd": 1.288
          },
          {
            "step": 100,
            "bn_drift_sd": 0.7585
          },
          {
            "step": 120,
            "bn_drift_sd": 1.0628
          },
          {
            "step": 128,
            "bn_drift_sd": 0.4739
          }
        ]
      },
      {
        "seed": 3,
        "method": "bn_no_sadl",
        "bn_drift_sd": 0.5869,
        "raw_success_rate": 92.67,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 7.33,
        "raw_final_dist": 0.0743,
        "recal_final_dist": 0.011,
        "pred_mse_raw": 0.0588,
        "rankme_h": 14.58,
        "rankme_z": 7.49,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.9983,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 8.2274
          },
          {
            "step": 40,
            "bn_drift_sd": 5.6017
          },
          {
            "step": 60,
            "bn_drift_sd": 2.7756
          },
          {
            "step": 80,
            "bn_drift_sd": 2.0153
          },
          {
            "step": 100,
            "bn_drift_sd": 0.5319
          },
          {
            "step": 120,
            "bn_drift_sd": 0.464
          },
          {
            "step": 128,
            "bn_drift_sd": 0.5401
          }
        ]
      },
      {
        "seed": 4,
        "method": "bn_no_sadl",
        "bn_drift_sd": 0.5684,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0238,
        "recal_final_dist": 0.0119,
        "pred_mse_raw": 0.18619,
        "rankme_h": 15.09,
        "rankme_z": 7.21,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.9978,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 12.0065
          },
          {
            "step": 40,
            "bn_drift_sd": 5.0715
          },
          {
            "step": 60,
            "bn_drift_sd": 6.0611
          },
          {
            "step": 80,
            "bn_drift_sd": 1.9783
          },
          {
            "step": 100,
            "bn_drift_sd": 1.103
          },
          {
            "step": 120,
            "bn_drift_sd": 0.4838
          },
          {
            "step": 128,
            "bn_drift_sd": 0.5732
          }
        ]
      },
      {
        "seed": 0,
        "method": "bn_vanilla_sadl",
        "bn_drift_sd": 0.1042,
        "raw_success_rate": 99.33,
        "recal_success_rate": 98.67,
        "eval_crash_pp": -0.67,
        "raw_final_dist": 0.0212,
        "recal_final_dist": 0.0212,
        "pred_mse_raw": 0.04338,
        "rankme_h": 49.4,
        "rankme_z": 20.65,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.151,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.7363
          },
          {
            "step": 40,
            "bn_drift_sd": 0.3108
          },
          {
            "step": 60,
            "bn_drift_sd": 0.1595
          },
          {
            "step": 80,
            "bn_drift_sd": 0.1296
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0696
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0966
          },
          {
            "step": 128,
            "bn_drift_sd": 0.1249
          }
        ]
      },
      {
        "seed": 1,
        "method": "bn_vanilla_sadl",
        "bn_drift_sd": 0.1013,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0124,
        "recal_final_dist": 0.0123,
        "pred_mse_raw": 0.02975,
        "rankme_h": 46.92,
        "rankme_z": 19.44,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.1912,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.5202
          },
          {
            "step": 40,
            "bn_drift_sd": 0.4719
          },
          {
            "step": 60,
            "bn_drift_sd": 0.2181
          },
          {
            "step": 80,
            "bn_drift_sd": 0.091
          },
          {
            "step": 100,
            "bn_drift_sd": 0.1029
          },
          {
            "step": 120,
            "bn_drift_sd": 0.133
          },
          {
            "step": 128,
            "bn_drift_sd": 0.1007
          }
        ]
      },
      {
        "seed": 2,
        "method": "bn_vanilla_sadl",
        "bn_drift_sd": 0.0844,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0117,
        "recal_final_dist": 0.0113,
        "pred_mse_raw": 0.03355,
        "rankme_h": 46.11,
        "rankme_z": 19.52,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.1652,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.6497
          },
          {
            "step": 40,
            "bn_drift_sd": 0.4118
          },
          {
            "step": 60,
            "bn_drift_sd": 0.2087
          },
          {
            "step": 80,
            "bn_drift_sd": 0.1603
          },
          {
            "step": 100,
            "bn_drift_sd": 0.1303
          },
          {
            "step": 120,
            "bn_drift_sd": 0.1419
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0986
          }
        ]
      },
      {
        "seed": 3,
        "method": "bn_vanilla_sadl",
        "bn_drift_sd": 0.0729,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0135,
        "recal_final_dist": 0.0136,
        "pred_mse_raw": 0.02595,
        "rankme_h": 45.33,
        "rankme_z": 17.86,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.141,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.8318
          },
          {
            "step": 40,
            "bn_drift_sd": 0.2815
          },
          {
            "step": 60,
            "bn_drift_sd": 0.1332
          },
          {
            "step": 80,
            "bn_drift_sd": 0.116
          },
          {
            "step": 100,
            "bn_drift_sd": 0.1385
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0729
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0826
          }
        ]
      },
      {
        "seed": 4,
        "method": "bn_vanilla_sadl",
        "bn_drift_sd": 0.0808,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0117,
        "recal_final_dist": 0.011,
        "pred_mse_raw": 0.03246,
        "rankme_h": 43.39,
        "rankme_z": 19.06,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.173,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.6587
          },
          {
            "step": 40,
            "bn_drift_sd": 0.3975
          },
          {
            "step": 60,
            "bn_drift_sd": 0.3039
          },
          {
            "step": 80,
            "bn_drift_sd": 0.1566
          },
          {
            "step": 100,
            "bn_drift_sd": 0.1541
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0879
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0742
          }
        ]
      },
      {
        "seed": 0,
        "method": "gauge_locked_streamsadl",
        "bn_drift_sd": 0.0,
        "raw_success_rate": 99.33,
        "recal_success_rate": 99.33,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.024,
        "recal_final_dist": 0.024,
        "pred_mse_raw": 0.20703,
        "rankme_h": 58.24,
        "rankme_z": 50.31,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.2029,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.0
          },
          {
            "step": 40,
            "bn_drift_sd": 0.0
          },
          {
            "step": 60,
            "bn_drift_sd": 0.0
          },
          {
            "step": 80,
            "bn_drift_sd": 0.0
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0
          }
        ]
      },
      {
        "seed": 1,
        "method": "gauge_locked_streamsadl",
        "bn_drift_sd": 0.0,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.02,
        "recal_final_dist": 0.02,
        "pred_mse_raw": 0.21076,
        "rankme_h": 57.68,
        "rankme_z": 50.1,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.1961,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.0
          },
          {
            "step": 40,
            "bn_drift_sd": 0.0
          },
          {
            "step": 60,
            "bn_drift_sd": 0.0
          },
          {
            "step": 80,
            "bn_drift_sd": 0.0
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0
          }
        ]
      },
      {
        "seed": 2,
        "method": "gauge_locked_streamsadl",
        "bn_drift_sd": 0.0,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0206,
        "recal_final_dist": 0.0206,
        "pred_mse_raw": 0.19732,
        "rankme_h": 55.28,
        "rankme_z": 49.16,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.2057,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.0
          },
          {
            "step": 40,
            "bn_drift_sd": 0.0
          },
          {
            "step": 60,
            "bn_drift_sd": 0.0
          },
          {
            "step": 80,
            "bn_drift_sd": 0.0
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0
          }
        ]
      },
      {
        "seed": 3,
        "method": "gauge_locked_streamsadl",
        "bn_drift_sd": 0.0,
        "raw_success_rate": 100.0,
        "recal_success_rate": 100.0,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0208,
        "recal_final_dist": 0.0208,
        "pred_mse_raw": 0.2142,
        "rankme_h": 57.6,
        "rankme_z": 50.88,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.1896,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.0
          },
          {
            "step": 40,
            "bn_drift_sd": 0.0
          },
          {
            "step": 60,
            "bn_drift_sd": 0.0
          },
          {
            "step": 80,
            "bn_drift_sd": 0.0
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0
          }
        ]
      },
      {
        "seed": 4,
        "method": "gauge_locked_streamsadl",
        "bn_drift_sd": 0.0,
        "raw_success_rate": 99.33,
        "recal_success_rate": 99.33,
        "eval_crash_pp": 0.0,
        "raw_final_dist": 0.0263,
        "recal_final_dist": 0.0263,
        "pred_mse_raw": 0.21523,
        "rankme_h": 57.56,
        "rankme_z": 51.02,
        "dead_dims_h_pct": 0.0,
        "mean_norm_h": 0.2113,
        "drift_curve": [
          {
            "step": 20,
            "bn_drift_sd": 0.0
          },
          {
            "step": 40,
            "bn_drift_sd": 0.0
          },
          {
            "step": 60,
            "bn_drift_sd": 0.0
          },
          {
            "step": 80,
            "bn_drift_sd": 0.0
          },
          {
            "step": 100,
            "bn_drift_sd": 0.0
          },
          {
            "step": 120,
            "bn_drift_sd": 0.0
          },
          {
            "step": 128,
            "bn_drift_sd": 0.0
          }
        ]
      }
    ]
  },
  "bench2": {
    "benchmark": "Bench 2: SADL#16 Non-BN Zero-Saddle & Sparse High-D Dropout Illusion",
    "device": "cpu",
    "seeds": [
      0,
      1,
      2,
      3,
      4
    ],
    "elapsed_sec": 124.66,
    "summary": {
      "SparseHighD_128": {
        "sparsity_pct": 84.6,
        "methods": {
          "vanilla_nonbn": {
            "probe_acc_mean": 94.18,
            "probe_acc_std": 0.38,
            "demand_q_mean": 0.0,
            "train_k_mean": 0.235,
            "eval_k_mean": 0.002,
            "illusion_gap_mean": 0.233,
            "eval_rankme_z_mean": 51.88,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "sigreg_sadl_nonbn": {
            "probe_acc_mean": 96.4,
            "probe_acc_std": 0.2,
            "demand_q_mean": 0.799,
            "train_k_mean": 0.947,
            "eval_k_mean": 0.093,
            "illusion_gap_mean": 0.8534,
            "eval_rankme_z_mean": 41.25,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "visreg_sadl_dropout": {
            "probe_acc_mean": 95.44,
            "probe_acc_std": 0.12,
            "demand_q_mean": 0.845,
            "train_k_mean": 0.946,
            "eval_k_mean": 0.429,
            "illusion_gap_mean": 0.5169,
            "eval_rankme_z_mean": 39.93,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "streamsadl_clean_smallinit": {
            "probe_acc_mean": 95.96,
            "probe_acc_std": 0.36,
            "demand_q_mean": 0.925,
            "train_k_mean": 0.934,
            "eval_k_mean": 0.934,
            "illusion_gap_mean": 0.0,
            "eval_rankme_z_mean": 62.42,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "streamsadl_clean": {
            "probe_acc_mean": 96.67,
            "probe_acc_std": 0.37,
            "demand_q_mean": 0.926,
            "train_k_mean": 0.924,
            "eval_k_mean": 0.924,
            "illusion_gap_mean": 0.0,
            "eval_rankme_z_mean": 62.64,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          }
        }
      },
      "Digits_64": {
        "sparsity_pct": 48.9,
        "methods": {
          "vanilla_nonbn": {
            "probe_acc_mean": 95.78,
            "probe_acc_std": 0.24,
            "demand_q_mean": 0.0,
            "train_k_mean": 0.234,
            "eval_k_mean": 0.002,
            "illusion_gap_mean": 0.2322,
            "eval_rankme_z_mean": 33.67,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "sigreg_sadl_nonbn": {
            "probe_acc_mean": 95.78,
            "probe_acc_std": 0.44,
            "demand_q_mean": 0.653,
            "train_k_mean": 0.783,
            "eval_k_mean": 0.088,
            "illusion_gap_mean": 0.6954,
            "eval_rankme_z_mean": 24.05,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "visreg_sadl_dropout": {
            "probe_acc_mean": 95.96,
            "probe_acc_std": 0.79,
            "demand_q_mean": 0.853,
            "train_k_mean": 0.956,
            "eval_k_mean": 0.409,
            "illusion_gap_mean": 0.5474,
            "eval_rankme_z_mean": 35.16,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "streamsadl_clean_smallinit": {
            "probe_acc_mean": 95.07,
            "probe_acc_std": 0.87,
            "demand_q_mean": 0.872,
            "train_k_mean": 0.639,
            "eval_k_mean": 0.639,
            "illusion_gap_mean": 0.0,
            "eval_rankme_z_mean": 60.3,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          },
          "streamsadl_clean": {
            "probe_acc_mean": 96.27,
            "probe_acc_std": 0.78,
            "demand_q_mean": 0.844,
            "train_k_mean": 0.602,
            "eval_k_mean": 0.602,
            "illusion_gap_mean": 0.0,
            "eval_rankme_z_mean": 59.31,
            "eval_dead_z_mean": 0.0,
            "collapses": 0
          }
        }
      }
    },
    "runs": [
      {
        "dataset": "SparseHighD_128",
        "method": "vanilla_nonbn",
        "seed": 0,
        "probe_acc": 94.44,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2631,
        "eval_supply_k": 0.0014,
        "dropout_illusion_gap": 0.2617,
        "eval_rankme_h": 52.27,
        "eval_rankme_z": 51.72,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "vanilla_nonbn",
        "seed": 1,
        "probe_acc": 94.67,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2243,
        "eval_supply_k": 0.0017,
        "dropout_illusion_gap": 0.2226,
        "eval_rankme_h": 52.51,
        "eval_rankme_z": 51.99,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "vanilla_nonbn",
        "seed": 2,
        "probe_acc": 93.56,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2163,
        "eval_supply_k": 0.0017,
        "dropout_illusion_gap": 0.2146,
        "eval_rankme_h": 52.48,
        "eval_rankme_z": 52.04,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "vanilla_nonbn",
        "seed": 3,
        "probe_acc": 94.22,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2232,
        "eval_supply_k": 0.002,
        "dropout_illusion_gap": 0.2212,
        "eval_rankme_h": 51.82,
        "eval_rankme_z": 51.19,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "vanilla_nonbn",
        "seed": 4,
        "probe_acc": 94.0,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2461,
        "eval_supply_k": 0.0013,
        "dropout_illusion_gap": 0.2448,
        "eval_rankme_h": 52.81,
        "eval_rankme_z": 52.44,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "sigreg_sadl_nonbn",
        "seed": 0,
        "probe_acc": 96.33,
        "demand_q_final": 0.7956,
        "train_supply_k": 0.9507,
        "eval_supply_k": 0.0581,
        "dropout_illusion_gap": 0.8926,
        "eval_rankme_h": 45.61,
        "eval_rankme_z": 42.0,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "sigreg_sadl_nonbn",
        "seed": 1,
        "probe_acc": 96.78,
        "demand_q_final": 0.8022,
        "train_supply_k": 0.9468,
        "eval_supply_k": 0.0964,
        "dropout_illusion_gap": 0.8505,
        "eval_rankme_h": 44.21,
        "eval_rankme_z": 40.54,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "sigreg_sadl_nonbn",
        "seed": 2,
        "probe_acc": 96.33,
        "demand_q_final": 0.795,
        "train_supply_k": 0.9482,
        "eval_supply_k": 0.1123,
        "dropout_illusion_gap": 0.8358,
        "eval_rankme_h": 45.12,
        "eval_rankme_z": 42.44,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "sigreg_sadl_nonbn",
        "seed": 3,
        "probe_acc": 96.22,
        "demand_q_final": 0.7986,
        "train_supply_k": 0.9421,
        "eval_supply_k": 0.0757,
        "dropout_illusion_gap": 0.8664,
        "eval_rankme_h": 43.14,
        "eval_rankme_z": 40.59,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "sigreg_sadl_nonbn",
        "seed": 4,
        "probe_acc": 96.33,
        "demand_q_final": 0.8018,
        "train_supply_k": 0.9458,
        "eval_supply_k": 0.1241,
        "dropout_illusion_gap": 0.8216,
        "eval_rankme_h": 42.98,
        "eval_rankme_z": 40.67,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "visreg_sadl_dropout",
        "seed": 0,
        "probe_acc": 95.44,
        "demand_q_final": 0.8561,
        "train_supply_k": 0.9577,
        "eval_supply_k": 0.4953,
        "dropout_illusion_gap": 0.4624,
        "eval_rankme_h": 40.46,
        "eval_rankme_z": 41.3,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "visreg_sadl_dropout",
        "seed": 1,
        "probe_acc": 95.67,
        "demand_q_final": 0.8374,
        "train_supply_k": 0.9409,
        "eval_supply_k": 0.3439,
        "dropout_illusion_gap": 0.597,
        "eval_rankme_h": 38.04,
        "eval_rankme_z": 38.99,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "visreg_sadl_dropout",
        "seed": 2,
        "probe_acc": 95.44,
        "demand_q_final": 0.8537,
        "train_supply_k": 0.9544,
        "eval_supply_k": 0.4691,
        "dropout_illusion_gap": 0.4853,
        "eval_rankme_h": 39.39,
        "eval_rankme_z": 41.06,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "visreg_sadl_dropout",
        "seed": 3,
        "probe_acc": 95.33,
        "demand_q_final": 0.8416,
        "train_supply_k": 0.9513,
        "eval_supply_k": 0.4701,
        "dropout_illusion_gap": 0.4812,
        "eval_rankme_h": 41.2,
        "eval_rankme_z": 41.21,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "visreg_sadl_dropout",
        "seed": 4,
        "probe_acc": 95.33,
        "demand_q_final": 0.8339,
        "train_supply_k": 0.9265,
        "eval_supply_k": 0.3677,
        "dropout_illusion_gap": 0.5588,
        "eval_rankme_h": 37.12,
        "eval_rankme_z": 37.11,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean_smallinit",
        "seed": 0,
        "probe_acc": 96.11,
        "demand_q_final": 0.9304,
        "train_supply_k": 0.9419,
        "eval_supply_k": 0.9419,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.22,
        "eval_rankme_z": 62.49,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean_smallinit",
        "seed": 1,
        "probe_acc": 95.89,
        "demand_q_final": 0.9162,
        "train_supply_k": 0.9249,
        "eval_supply_k": 0.9249,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.05,
        "eval_rankme_z": 62.28,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean_smallinit",
        "seed": 2,
        "probe_acc": 96.56,
        "demand_q_final": 0.9252,
        "train_supply_k": 0.9339,
        "eval_supply_k": 0.9339,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.2,
        "eval_rankme_z": 62.48,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean_smallinit",
        "seed": 3,
        "probe_acc": 95.56,
        "demand_q_final": 0.9287,
        "train_supply_k": 0.9366,
        "eval_supply_k": 0.9366,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.16,
        "eval_rankme_z": 62.41,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean_smallinit",
        "seed": 4,
        "probe_acc": 95.67,
        "demand_q_final": 0.9246,
        "train_supply_k": 0.9328,
        "eval_supply_k": 0.9328,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.18,
        "eval_rankme_z": 62.42,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean",
        "seed": 0,
        "probe_acc": 97.0,
        "demand_q_final": 0.9295,
        "train_supply_k": 0.9308,
        "eval_supply_k": 0.9308,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.16,
        "eval_rankme_z": 62.69,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean",
        "seed": 1,
        "probe_acc": 96.67,
        "demand_q_final": 0.9293,
        "train_supply_k": 0.9276,
        "eval_supply_k": 0.9276,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 61.91,
        "eval_rankme_z": 62.71,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean",
        "seed": 2,
        "probe_acc": 96.44,
        "demand_q_final": 0.9318,
        "train_supply_k": 0.9262,
        "eval_supply_k": 0.9262,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.19,
        "eval_rankme_z": 62.63,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean",
        "seed": 3,
        "probe_acc": 96.11,
        "demand_q_final": 0.9214,
        "train_supply_k": 0.9178,
        "eval_supply_k": 0.9178,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.05,
        "eval_rankme_z": 62.57,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "SparseHighD_128",
        "method": "streamsadl_clean",
        "seed": 4,
        "probe_acc": 97.11,
        "demand_q_final": 0.9176,
        "train_supply_k": 0.9155,
        "eval_supply_k": 0.9155,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 62.29,
        "eval_rankme_z": 62.59,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "vanilla_nonbn",
        "seed": 0,
        "probe_acc": 95.56,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2427,
        "eval_supply_k": 0.002,
        "dropout_illusion_gap": 0.2406,
        "eval_rankme_h": 34.09,
        "eval_rankme_z": 33.75,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "vanilla_nonbn",
        "seed": 1,
        "probe_acc": 96.22,
        "demand_q_final": 0.0,
        "train_supply_k": 0.2367,
        "eval_supply_k": 0.0023,
        "dropout_illusion_gap": 0.2345,
        "eval_rankme_h": 34.06,
        "eval_rankme_z": 33.91,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "vanilla_nonbn",
        "seed": 2,
        "probe_acc": 95.56,
        "demand_q_final": 0.0,
        "train_supply_k": 0.228,
        "eval_supply_k": 0.0016,
        "dropout_illusion_gap": 0.2263,
        "eval_rankme_h": 34.12,
        "eval_rankme_z": 33.56,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "vanilla_nonbn",
        "seed": 3,
        "probe_acc": 95.78,
        "demand_q_final": 0.0,
        "train_supply_k": 0.229,
        "eval_supply_k": 0.0018,
        "dropout_illusion_gap": 0.2272,
        "eval_rankme_h": 34.51,
        "eval_rankme_z": 34.23,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "vanilla_nonbn",
        "seed": 4,
        "probe_acc": 95.78,
        "demand_q_final": 0.0,
        "train_supply_k": 0.235,
        "eval_supply_k": 0.0023,
        "dropout_illusion_gap": 0.2326,
        "eval_rankme_h": 33.36,
        "eval_rankme_z": 32.92,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "sigreg_sadl_nonbn",
        "seed": 0,
        "probe_acc": 96.44,
        "demand_q_final": 0.6628,
        "train_supply_k": 0.804,
        "eval_supply_k": 0.1137,
        "dropout_illusion_gap": 0.6903,
        "eval_rankme_h": 30.12,
        "eval_rankme_z": 25.4,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "sigreg_sadl_nonbn",
        "seed": 1,
        "probe_acc": 96.0,
        "demand_q_final": 0.6752,
        "train_supply_k": 0.8092,
        "eval_supply_k": 0.0925,
        "dropout_illusion_gap": 0.7167,
        "eval_rankme_h": 29.42,
        "eval_rankme_z": 25.01,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "sigreg_sadl_nonbn",
        "seed": 2,
        "probe_acc": 95.11,
        "demand_q_final": 0.6078,
        "train_supply_k": 0.7301,
        "eval_supply_k": 0.0524,
        "dropout_illusion_gap": 0.6777,
        "eval_rankme_h": 29.71,
        "eval_rankme_z": 22.59,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "sigreg_sadl_nonbn",
        "seed": 3,
        "probe_acc": 95.78,
        "demand_q_final": 0.6657,
        "train_supply_k": 0.801,
        "eval_supply_k": 0.0977,
        "dropout_illusion_gap": 0.7033,
        "eval_rankme_h": 30.41,
        "eval_rankme_z": 25.0,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "sigreg_sadl_nonbn",
        "seed": 4,
        "probe_acc": 95.56,
        "demand_q_final": 0.6522,
        "train_supply_k": 0.7724,
        "eval_supply_k": 0.0836,
        "dropout_illusion_gap": 0.6888,
        "eval_rankme_h": 27.22,
        "eval_rankme_z": 22.23,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "visreg_sadl_dropout",
        "seed": 0,
        "probe_acc": 97.11,
        "demand_q_final": 0.8462,
        "train_supply_k": 0.9532,
        "eval_supply_k": 0.4091,
        "dropout_illusion_gap": 0.5441,
        "eval_rankme_h": 33.67,
        "eval_rankme_z": 35.54,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "visreg_sadl_dropout",
        "seed": 1,
        "probe_acc": 95.11,
        "demand_q_final": 0.8506,
        "train_supply_k": 0.9541,
        "eval_supply_k": 0.3809,
        "dropout_illusion_gap": 0.5732,
        "eval_rankme_h": 32.29,
        "eval_rankme_z": 34.29,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "visreg_sadl_dropout",
        "seed": 2,
        "probe_acc": 95.33,
        "demand_q_final": 0.8575,
        "train_supply_k": 0.9627,
        "eval_supply_k": 0.456,
        "dropout_illusion_gap": 0.5066,
        "eval_rankme_h": 34.23,
        "eval_rankme_z": 35.73,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "visreg_sadl_dropout",
        "seed": 3,
        "probe_acc": 95.56,
        "demand_q_final": 0.853,
        "train_supply_k": 0.9547,
        "eval_supply_k": 0.3918,
        "dropout_illusion_gap": 0.5628,
        "eval_rankme_h": 33.94,
        "eval_rankme_z": 35.61,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "visreg_sadl_dropout",
        "seed": 4,
        "probe_acc": 96.67,
        "demand_q_final": 0.8553,
        "train_supply_k": 0.9575,
        "eval_supply_k": 0.4074,
        "dropout_illusion_gap": 0.5501,
        "eval_rankme_h": 32.42,
        "eval_rankme_z": 34.64,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean_smallinit",
        "seed": 0,
        "probe_acc": 93.56,
        "demand_q_final": 0.8792,
        "train_supply_k": 0.6502,
        "eval_supply_k": 0.6502,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.83,
        "eval_rankme_z": 59.99,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean_smallinit",
        "seed": 1,
        "probe_acc": 95.56,
        "demand_q_final": 0.866,
        "train_supply_k": 0.6351,
        "eval_supply_k": 0.6351,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.33,
        "eval_rankme_z": 60.5,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean_smallinit",
        "seed": 2,
        "probe_acc": 94.67,
        "demand_q_final": 0.8665,
        "train_supply_k": 0.6327,
        "eval_supply_k": 0.6327,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.01,
        "eval_rankme_z": 60.06,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean_smallinit",
        "seed": 3,
        "probe_acc": 96.0,
        "demand_q_final": 0.8723,
        "train_supply_k": 0.6332,
        "eval_supply_k": 0.6332,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.4,
        "eval_rankme_z": 60.05,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean_smallinit",
        "seed": 4,
        "probe_acc": 95.56,
        "demand_q_final": 0.8744,
        "train_supply_k": 0.6442,
        "eval_supply_k": 0.6442,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 42.93,
        "eval_rankme_z": 60.89,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean",
        "seed": 0,
        "probe_acc": 96.0,
        "demand_q_final": 0.8366,
        "train_supply_k": 0.5945,
        "eval_supply_k": 0.5945,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.27,
        "eval_rankme_z": 59.45,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean",
        "seed": 1,
        "probe_acc": 95.78,
        "demand_q_final": 0.8501,
        "train_supply_k": 0.5966,
        "eval_supply_k": 0.5966,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.99,
        "eval_rankme_z": 59.14,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean",
        "seed": 2,
        "probe_acc": 97.56,
        "demand_q_final": 0.8364,
        "train_supply_k": 0.5785,
        "eval_supply_k": 0.5785,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 44.09,
        "eval_rankme_z": 59.34,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean",
        "seed": 3,
        "probe_acc": 95.33,
        "demand_q_final": 0.8412,
        "train_supply_k": 0.6257,
        "eval_supply_k": 0.6257,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.86,
        "eval_rankme_z": 59.82,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      },
      {
        "dataset": "Digits_64",
        "method": "streamsadl_clean",
        "seed": 4,
        "probe_acc": 96.67,
        "demand_q_final": 0.8535,
        "train_supply_k": 0.6148,
        "eval_supply_k": 0.6148,
        "dropout_illusion_gap": 0.0,
        "eval_rankme_h": 43.6,
        "eval_rankme_z": 58.82,
        "eval_dead_h_pct": 0.0,
        "eval_dead_z_pct": 0.0,
        "collapsed": false
      }
    ]
  },
  "bench3": {
    "benchmark": "Bench 3: Small-Batch Scaling & Online Continual JEPA",
    "device": "cpu",
    "elapsed_sec": 190.45,
    "part_3a_small_batch": {
      "batch_sizes": [
        4,
        8,
        16,
        32,
        64,
        128
      ],
      "methods": [
        "no_reg",
        "vanilla_sadl",
        "streamsadl_sqrt",
        "streamsadl_exact"
      ],
      "dim": 128,
      "table": {
        "4": {
          "no_reg": {
            "probe_r2_mean": 0.9628,
            "probe_r2_std": 0.0014,
            "rankme_h_mean": 68.9,
            "rankme_h_std": 0.67,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.9547,
            "probe_r2_std": 0.0034,
            "rankme_h_mean": 42.41,
            "rankme_h_std": 0.44,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0158
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.9565,
            "probe_r2_std": 0.0054,
            "rankme_h_mean": 46.21,
            "rankme_h_std": 3.29,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.036
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.9664,
            "probe_r2_std": 0.0008,
            "rankme_h_mean": 55.59,
            "rankme_h_std": 1.7,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0817
          }
        },
        "8": {
          "no_reg": {
            "probe_r2_mean": 0.9624,
            "probe_r2_std": 0.0016,
            "rankme_h_mean": 68.38,
            "rankme_h_std": 0.56,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.9459,
            "probe_r2_std": 0.0024,
            "rankme_h_mean": 34.99,
            "rankme_h_std": 0.71,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0036
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.961,
            "probe_r2_std": 0.0018,
            "rankme_h_mean": 47.68,
            "rankme_h_std": 3.42,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0193
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.9721,
            "probe_r2_std": 0.0012,
            "rankme_h_mean": 63.17,
            "rankme_h_std": 2.08,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0636
          }
        },
        "16": {
          "no_reg": {
            "probe_r2_mean": 0.9635,
            "probe_r2_std": 0.0016,
            "rankme_h_mean": 67.96,
            "rankme_h_std": 0.43,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.9448,
            "probe_r2_std": 0.0022,
            "rankme_h_mean": 36.64,
            "rankme_h_std": 1.08,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.003
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.9682,
            "probe_r2_std": 0.0011,
            "rankme_h_mean": 53.36,
            "rankme_h_std": 2.07,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0136
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.9749,
            "probe_r2_std": 0.0006,
            "rankme_h_mean": 71.25,
            "rankme_h_std": 0.81,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0267
          }
        },
        "32": {
          "no_reg": {
            "probe_r2_mean": 0.9632,
            "probe_r2_std": 0.0015,
            "rankme_h_mean": 67.6,
            "rankme_h_std": 0.37,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.9736,
            "probe_r2_std": 0.0003,
            "rankme_h_mean": 53.53,
            "rankme_h_std": 0.35,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0969
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.9741,
            "probe_r2_std": 0.0015,
            "rankme_h_mean": 61.85,
            "rankme_h_std": 1.19,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0108
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.9762,
            "probe_r2_std": 0.0007,
            "rankme_h_mean": 81.36,
            "rankme_h_std": 0.68,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0093
          }
        },
        "64": {
          "no_reg": {
            "probe_r2_mean": 0.963,
            "probe_r2_std": 0.0016,
            "rankme_h_mean": 67.01,
            "rankme_h_std": 0.76,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.977,
            "probe_r2_std": 0.0011,
            "rankme_h_mean": 67.3,
            "rankme_h_std": 2.34,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0865
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.9793,
            "probe_r2_std": 0.0007,
            "rankme_h_mean": 75.37,
            "rankme_h_std": 1.79,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0061
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.974,
            "probe_r2_std": 0.0006,
            "rankme_h_mean": 86.9,
            "rankme_h_std": 0.62,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0064
          }
        },
        "128": {
          "no_reg": {
            "probe_r2_mean": 0.9627,
            "probe_r2_std": 0.0016,
            "rankme_h_mean": 66.28,
            "rankme_h_std": 0.67,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0
          },
          "vanilla_sadl": {
            "probe_r2_mean": 0.9766,
            "probe_r2_std": 0.0016,
            "rankme_h_mean": 61.17,
            "rankme_h_std": 1.99,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.031
          },
          "streamsadl_sqrt": {
            "probe_r2_mean": 0.9773,
            "probe_r2_std": 0.0005,
            "rankme_h_mean": 88.34,
            "rankme_h_std": 0.82,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0174
          },
          "streamsadl_exact": {
            "probe_r2_mean": 0.9718,
            "probe_r2_std": 0.001,
            "rankme_h_mean": 93.16,
            "rankme_h_std": 0.74,
            "dead_h_mean": 0.0,
            "cap_est_error_mean": 0.0213
          }
        }
      }
    },
    "part_3b_online_continual": {
      "seeds": [
        0,
        1,
        2,
        3,
        4
      ],
      "methods": [
        "frozen_jepa",
        "jepa_ttt_pred_only",
        "naive_online_ft",
        "online_vanilla_sadl",
        "online_vanilla_sadl_anchor",
        "streamsadl_ft_anchor",
        "streamsadl_lora_anchor"
      ],
      "summary": {
        "frozen_jepa": {
          "env_a_sr_mean": 73.8,
          "env_a_sr_std": 4.31,
          "env_b_sr_mean": 5.0,
          "env_b_sr_std": 2.9,
          "forgetting_pp": 0.0,
          "harmonic_sr_mean": 9.16,
          "env_b_pred_mse_mean": 226.7664,
          "env_b_rankme_h_mean": 32.57,
          "env_b_dead_h_mean": 0.0
        },
        "jepa_ttt_pred_only": {
          "env_a_sr_mean": 12.8,
          "env_a_sr_std": 3.43,
          "env_b_sr_mean": 4.0,
          "env_b_sr_std": 1.41,
          "forgetting_pp": 61.0,
          "harmonic_sr_mean": 5.87,
          "env_b_pred_mse_mean": 0.3574,
          "env_b_rankme_h_mean": 32.57,
          "env_b_dead_h_mean": 0.0
        },
        "naive_online_ft": {
          "env_a_sr_mean": 0.0,
          "env_a_sr_std": 0.0,
          "env_b_sr_mean": 3.8,
          "env_b_sr_std": 1.33,
          "forgetting_pp": 73.8,
          "harmonic_sr_mean": 0.0,
          "env_b_pred_mse_mean": 1.6602,
          "env_b_rankme_h_mean": 25.82,
          "env_b_dead_h_mean": 13.96
        },
        "online_vanilla_sadl": {
          "env_a_sr_mean": 4.6,
          "env_a_sr_std": 8.71,
          "env_b_sr_mean": 17.6,
          "env_b_sr_std": 25.75,
          "forgetting_pp": 69.2,
          "harmonic_sr_mean": 7.02,
          "env_b_pred_mse_mean": 24.4923,
          "env_b_rankme_h_mean": 3.14,
          "env_b_dead_h_mean": 0.0
        },
        "online_vanilla_sadl_anchor": {
          "env_a_sr_mean": 65.2,
          "env_a_sr_std": 4.35,
          "env_b_sr_mean": 66.6,
          "env_b_sr_std": 1.36,
          "forgetting_pp": 8.6,
          "harmonic_sr_mean": 65.81,
          "env_b_pred_mse_mean": 0.0776,
          "env_b_rankme_h_mean": 11.28,
          "env_b_dead_h_mean": 0.0
        },
        "streamsadl_lora_anchor": {
          "env_a_sr_mean": 71.8,
          "env_a_sr_std": 2.32,
          "env_b_sr_mean": 56.0,
          "env_b_sr_std": 25.49,
          "forgetting_pp": 2.0,
          "harmonic_sr_mean": 57.93,
          "env_b_pred_mse_mean": 53.4355,
          "env_b_rankme_h_mean": 10.72,
          "env_b_dead_h_mean": 0.0
        },
        "streamsadl_ft_anchor": {
          "env_a_sr_mean": 54.8,
          "env_a_sr_std": 2.4,
          "env_b_sr_mean": 32.4,
          "env_b_sr_std": 29.51,
          "forgetting_pp": 19.0,
          "harmonic_sr_mean": 32.49,
          "env_b_pred_mse_mean": 56.6054,
          "env_b_rankme_h_mean": 15.75,
          "env_b_dead_h_mean": 0.0
        }
      },
      "runs": [
        {
          "seed": 0,
          "method": "frozen_jepa",
          "env_a_sr": 72.0,
          "env_b_sr": 7.0,
          "harmonic_sr": 12.76,
          "env_a_pred_mse": 0.2209,
          "env_b_pred_mse": 699.928,
          "env_b_rankme_h": 35.62,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "jepa_ttt_pred_only",
          "env_a_sr": 17.0,
          "env_b_sr": 2.0,
          "harmonic_sr": 3.58,
          "env_a_pred_mse": 0.3169,
          "env_b_pred_mse": 0.4897,
          "env_b_rankme_h": 35.62,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "naive_online_ft",
          "env_a_sr": 0.0,
          "env_b_sr": 2.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 0.3906,
          "env_b_pred_mse": 2.6623,
          "env_b_rankme_h": 28.38,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "online_vanilla_sadl",
          "env_a_sr": 0.0,
          "env_b_sr": 2.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 18.4501,
          "env_b_pred_mse": 16.8398,
          "env_b_rankme_h": 1.88,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "online_vanilla_sadl_anchor",
          "env_a_sr": 61.0,
          "env_b_sr": 67.0,
          "harmonic_sr": 63.86,
          "env_a_pred_mse": 0.3319,
          "env_b_pred_mse": 0.0815,
          "env_b_rankme_h": 11.4,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "streamsadl_lora_anchor",
          "env_a_sr": 69.0,
          "env_b_sr": 71.0,
          "harmonic_sr": 69.99,
          "env_a_pred_mse": 0.4061,
          "env_b_pred_mse": 0.047,
          "env_b_rankme_h": 7.57,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "frozen_jepa",
          "env_a_sr": 74.0,
          "env_b_sr": 8.0,
          "harmonic_sr": 14.44,
          "env_a_pred_mse": 0.2098,
          "env_b_pred_mse": 139.4831,
          "env_b_rankme_h": 36.63,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "jepa_ttt_pred_only",
          "env_a_sr": 10.0,
          "env_b_sr": 3.0,
          "harmonic_sr": 4.62,
          "env_a_pred_mse": 0.3269,
          "env_b_pred_mse": 0.3821,
          "env_b_rankme_h": 36.63,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "naive_online_ft",
          "env_a_sr": 0.0,
          "env_b_sr": 3.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 0.4964,
          "env_b_pred_mse": 2.1689,
          "env_b_rankme_h": 31.78,
          "env_b_dead_h": 15.62
        },
        {
          "seed": 1,
          "method": "online_vanilla_sadl",
          "env_a_sr": 22.0,
          "env_b_sr": 69.0,
          "harmonic_sr": 33.36,
          "env_a_pred_mse": 0.7443,
          "env_b_pred_mse": 0.0122,
          "env_b_rankme_h": 8.12,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "online_vanilla_sadl_anchor",
          "env_a_sr": 66.0,
          "env_b_sr": 69.0,
          "harmonic_sr": 67.47,
          "env_a_pred_mse": 0.3337,
          "env_b_pred_mse": 0.1305,
          "env_b_rankme_h": 11.11,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "streamsadl_lora_anchor",
          "env_a_sr": 73.0,
          "env_b_sr": 71.0,
          "harmonic_sr": 71.99,
          "env_a_pred_mse": 0.341,
          "env_b_pred_mse": 0.0359,
          "env_b_rankme_h": 6.8,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "frozen_jepa",
          "env_a_sr": 70.0,
          "env_b_sr": 2.0,
          "harmonic_sr": 3.89,
          "env_a_pred_mse": 0.2217,
          "env_b_pred_mse": 73.1505,
          "env_b_rankme_h": 30.49,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "jepa_ttt_pred_only",
          "env_a_sr": 13.0,
          "env_b_sr": 6.0,
          "harmonic_sr": 8.21,
          "env_a_pred_mse": 0.3561,
          "env_b_pred_mse": 0.275,
          "env_b_rankme_h": 30.49,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "naive_online_ft",
          "env_a_sr": 0.0,
          "env_b_sr": 6.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 0.3523,
          "env_b_pred_mse": 2.5151,
          "env_b_rankme_h": 31.99,
          "env_b_dead_h": 7.29
        },
        {
          "seed": 2,
          "method": "online_vanilla_sadl",
          "env_a_sr": 1.0,
          "env_b_sr": 7.0,
          "harmonic_sr": 1.75,
          "env_a_pred_mse": 74.5351,
          "env_b_pred_mse": 68.9901,
          "env_b_rankme_h": 1.7,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "online_vanilla_sadl_anchor",
          "env_a_sr": 67.0,
          "env_b_sr": 65.0,
          "harmonic_sr": 65.98,
          "env_a_pred_mse": 0.3203,
          "env_b_pred_mse": 0.051,
          "env_b_rankme_h": 11.24,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "streamsadl_lora_anchor",
          "env_a_sr": 74.0,
          "env_b_sr": 6.0,
          "harmonic_sr": 11.1,
          "env_a_pred_mse": 0.324,
          "env_b_pred_mse": 267.0492,
          "env_b_rankme_h": 24.17,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "frozen_jepa",
          "env_a_sr": 71.0,
          "env_b_sr": 7.0,
          "harmonic_sr": 12.74,
          "env_a_pred_mse": 0.2034,
          "env_b_pred_mse": 30.1098,
          "env_b_rankme_h": 27.72,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "jepa_ttt_pred_only",
          "env_a_sr": 16.0,
          "env_b_sr": 5.0,
          "harmonic_sr": 7.62,
          "env_a_pred_mse": 0.3463,
          "env_b_pred_mse": 0.3246,
          "env_b_rankme_h": 27.72,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "naive_online_ft",
          "env_a_sr": 0.0,
          "env_b_sr": 4.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 0.3132,
          "env_b_pred_mse": 0.9114,
          "env_b_rankme_h": 32.64,
          "env_b_dead_h": 46.88
        },
        {
          "seed": 3,
          "method": "online_vanilla_sadl",
          "env_a_sr": 0.0,
          "env_b_sr": 5.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 27.221,
          "env_b_pred_mse": 25.0355,
          "env_b_rankme_h": 1.94,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "online_vanilla_sadl_anchor",
          "env_a_sr": 60.0,
          "env_b_sr": 66.0,
          "harmonic_sr": 62.86,
          "env_a_pred_mse": 0.3136,
          "env_b_pred_mse": 0.0571,
          "env_b_rankme_h": 10.67,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "streamsadl_lora_anchor",
          "env_a_sr": 69.0,
          "env_b_sr": 73.0,
          "harmonic_sr": 70.94,
          "env_a_pred_mse": 0.3411,
          "env_b_pred_mse": 0.0198,
          "env_b_rankme_h": 8.2,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "frozen_jepa",
          "env_a_sr": 82.0,
          "env_b_sr": 1.0,
          "harmonic_sr": 1.98,
          "env_a_pred_mse": 0.2072,
          "env_b_pred_mse": 191.1607,
          "env_b_rankme_h": 32.41,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "jepa_ttt_pred_only",
          "env_a_sr": 8.0,
          "env_b_sr": 4.0,
          "harmonic_sr": 5.33,
          "env_a_pred_mse": 0.3156,
          "env_b_pred_mse": 0.3154,
          "env_b_rankme_h": 32.41,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "naive_online_ft",
          "env_a_sr": 0.0,
          "env_b_sr": 4.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 0.4005,
          "env_b_pred_mse": 0.0434,
          "env_b_rankme_h": 4.29,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "online_vanilla_sadl",
          "env_a_sr": 0.0,
          "env_b_sr": 5.0,
          "harmonic_sr": 0.0,
          "env_a_pred_mse": 11.7174,
          "env_b_pred_mse": 11.5838,
          "env_b_rankme_h": 2.04,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "online_vanilla_sadl_anchor",
          "env_a_sr": 72.0,
          "env_b_sr": 66.0,
          "harmonic_sr": 68.87,
          "env_a_pred_mse": 0.315,
          "env_b_pred_mse": 0.0677,
          "env_b_rankme_h": 12.0,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "streamsadl_lora_anchor",
          "env_a_sr": 74.0,
          "env_b_sr": 59.0,
          "harmonic_sr": 65.65,
          "env_a_pred_mse": 0.3663,
          "env_b_pred_mse": 0.0257,
          "env_b_rankme_h": 6.86,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 0,
          "method": "streamsadl_ft_anchor",
          "env_a_sr": 53.0,
          "env_b_sr": 1.0,
          "harmonic_sr": 1.96,
          "env_a_pred_mse": 0.3295,
          "env_b_pred_mse": 253.108,
          "env_b_rankme_h": 26.72,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 1,
          "method": "streamsadl_ft_anchor",
          "env_a_sr": 56.0,
          "env_b_sr": 8.0,
          "harmonic_sr": 14.0,
          "env_a_pred_mse": 0.3187,
          "env_b_pred_mse": 29.8649,
          "env_b_rankme_h": 23.74,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 2,
          "method": "streamsadl_ft_anchor",
          "env_a_sr": 57.0,
          "env_b_sr": 17.0,
          "harmonic_sr": 26.19,
          "env_a_pred_mse": 0.3683,
          "env_b_pred_mse": 0.0201,
          "env_b_rankme_h": 9.9,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 3,
          "method": "streamsadl_ft_anchor",
          "env_a_sr": 51.0,
          "env_b_sr": 68.0,
          "harmonic_sr": 58.29,
          "env_a_pred_mse": 0.3037,
          "env_b_pred_mse": 0.0198,
          "env_b_rankme_h": 9.25,
          "env_b_dead_h": 0.0
        },
        {
          "seed": 4,
          "method": "streamsadl_ft_anchor",
          "env_a_sr": 57.0,
          "env_b_sr": 68.0,
          "harmonic_sr": 62.02,
          "env_a_pred_mse": 0.3106,
          "env_b_pred_mse": 0.014,
          "env_b_rankme_h": 9.16,
          "env_b_dead_h": 0.0
        }
      ],
      "rollouts": {
        "frozen_jepa": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": false,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.083,
                  -0.519
                ],
                [
                  0.037,
                  -0.422
                ],
                [
                  0.004,
                  -0.339
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ],
                [
                  -0.025,
                  -0.269
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": true,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.58,
                  -0.214
                ],
                [
                  0.631,
                  -0.077
                ],
                [
                  0.659,
                  0.065
                ],
                [
                  0.696,
                  0.203
                ],
                [
                  0.733,
                  0.327
                ],
                [
                  0.758,
                  0.404
                ],
                [
                  0.734,
                  0.419
                ],
                [
                  0.725,
                  0.414
                ],
                [
                  0.728,
                  0.412
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ],
                [
                  0.729,
                  0.413
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": true,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.349,
                  0.049
                ],
                [
                  0.434,
                  -0.099
                ],
                [
                  0.507,
                  -0.249
                ],
                [
                  0.564,
                  -0.398
                ],
                [
                  0.59,
                  -0.546
                ],
                [
                  0.597,
                  -0.694
                ],
                [
                  0.576,
                  -0.814
                ],
                [
                  0.574,
                  -0.867
                ],
                [
                  0.568,
                  -0.882
                ],
                [
                  0.564,
                  -0.884
                ],
                [
                  0.562,
                  -0.883
                ],
                [
                  0.561,
                  -0.883
                ],
                [
                  0.56,
                  -0.883
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.56,
                  -0.882
                ],
                [
                  0.559,
                  -0.882
                ],
                [
                  0.559,
                  -0.882
                ],
                [
                  0.559,
                  -0.882
                ],
                [
                  0.559,
                  -0.882
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": true,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.537,
                  0.217
                ],
                [
                  -0.462,
                  0.105
                ],
                [
                  -0.386,
                  -0.003
                ],
                [
                  -0.334,
                  -0.128
                ],
                [
                  -0.318,
                  -0.223
                ],
                [
                  -0.269,
                  -0.161
                ],
                [
                  -0.296,
                  -0.195
                ],
                [
                  -0.283,
                  -0.176
                ],
                [
                  -0.293,
                  -0.188
                ],
                [
                  -0.287,
                  -0.18
                ],
                [
                  -0.291,
                  -0.185
                ],
                [
                  -0.289,
                  -0.182
                ],
                [
                  -0.29,
                  -0.184
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.29,
                  -0.184
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.29,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ],
                [
                  -0.289,
                  -0.183
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.4,
                  0.374
                ],
                [
                  0.296,
                  0.228
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ],
                [
                  0.223,
                  0.088
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.4,
                  0.575
                ],
                [
                  -0.423,
                  0.631
                ],
                [
                  -0.446,
                  0.688
                ],
                [
                  -0.47,
                  0.746
                ],
                [
                  -0.493,
                  0.807
                ],
                [
                  -0.516,
                  0.867
                ],
                [
                  -0.539,
                  0.9
                ],
                [
                  -0.562,
                  0.9
                ],
                [
                  -0.586,
                  0.9
                ],
                [
                  -0.61,
                  0.9
                ],
                [
                  -0.634,
                  0.9
                ],
                [
                  -0.658,
                  0.9
                ],
                [
                  -0.683,
                  0.9
                ],
                [
                  -0.708,
                  0.9
                ],
                [
                  -0.733,
                  0.9
                ],
                [
                  -0.758,
                  0.9
                ],
                [
                  -0.783,
                  0.9
                ],
                [
                  -0.808,
                  0.9
                ],
                [
                  -0.833,
                  0.9
                ],
                [
                  -0.858,
                  0.9
                ],
                [
                  -0.882,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": true,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.609,
                  -0.237
                ],
                [
                  0.589,
                  -0.185
                ],
                [
                  0.57,
                  -0.132
                ],
                [
                  0.551,
                  -0.079
                ],
                [
                  0.531,
                  -0.026
                ],
                [
                  0.512,
                  0.028
                ],
                [
                  0.494,
                  0.083
                ],
                [
                  0.476,
                  0.139
                ],
                [
                  0.46,
                  0.196
                ],
                [
                  0.446,
                  0.253
                ],
                [
                  0.434,
                  0.31
                ],
                [
                  0.422,
                  0.366
                ],
                [
                  0.409,
                  0.422
                ],
                [
                  0.394,
                  0.477
                ],
                [
                  0.377,
                  0.533
                ],
                [
                  0.359,
                  0.59
                ],
                [
                  0.34,
                  0.648
                ],
                [
                  0.32,
                  0.707
                ],
                [
                  0.3,
                  0.768
                ],
                [
                  0.281,
                  0.829
                ],
                [
                  0.263,
                  0.891
                ],
                [
                  0.244,
                  0.9
                ],
                [
                  0.226,
                  0.9
                ],
                [
                  0.207,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.069,
                  -0.477
                ],
                [
                  0.054,
                  -0.417
                ],
                [
                  0.039,
                  -0.357
                ],
                [
                  0.026,
                  -0.297
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ],
                [
                  0.013,
                  -0.237
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.692,
                  0.484
                ],
                [
                  -0.717,
                  0.538
                ],
                [
                  -0.742,
                  0.593
                ],
                [
                  -0.766,
                  0.65
                ],
                [
                  -0.79,
                  0.708
                ],
                [
                  -0.815,
                  0.766
                ],
                [
                  -0.84,
                  0.823
                ],
                [
                  -0.866,
                  0.882
                ],
                [
                  -0.89,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": false,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.621,
                  0.031
                ],
                [
                  0.61,
                  0.092
                ],
                [
                  0.6,
                  0.154
                ],
                [
                  0.591,
                  0.217
                ],
                [
                  0.582,
                  0.28
                ],
                [
                  0.573,
                  0.344
                ],
                [
                  0.563,
                  0.407
                ],
                [
                  0.552,
                  0.47
                ],
                [
                  0.541,
                  0.532
                ],
                [
                  0.528,
                  0.595
                ],
                [
                  0.515,
                  0.658
                ],
                [
                  0.502,
                  0.723
                ],
                [
                  0.488,
                  0.789
                ],
                [
                  0.475,
                  0.857
                ],
                [
                  0.462,
                  0.9
                ],
                [
                  0.45,
                  0.9
                ],
                [
                  0.437,
                  0.9
                ],
                [
                  0.425,
                  0.9
                ],
                [
                  0.412,
                  0.9
                ],
                [
                  0.4,
                  0.9
                ],
                [
                  0.388,
                  0.9
                ],
                [
                  0.375,
                  0.9
                ],
                [
                  0.363,
                  0.9
                ],
                [
                  0.351,
                  0.9
                ]
              ]
            }
          ]
        },
        "jepa_ttt_pred_only": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": true,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.109,
                  -0.591
                ],
                [
                  0.069,
                  -0.541
                ],
                [
                  0.029,
                  -0.495
                ],
                [
                  -0.007,
                  -0.453
                ],
                [
                  -0.038,
                  -0.414
                ],
                [
                  -0.067,
                  -0.375
                ],
                [
                  -0.097,
                  -0.333
                ],
                [
                  -0.131,
                  -0.285
                ],
                [
                  -0.168,
                  -0.232
                ],
                [
                  -0.204,
                  -0.172
                ],
                [
                  -0.239,
                  -0.106
                ],
                [
                  -0.269,
                  -0.04
                ],
                [
                  -0.294,
                  0.023
                ],
                [
                  -0.312,
                  0.084
                ],
                [
                  -0.322,
                  0.147
                ],
                [
                  -0.325,
                  0.201
                ],
                [
                  -0.33,
                  0.233
                ],
                [
                  -0.338,
                  0.249
                ],
                [
                  -0.345,
                  0.258
                ],
                [
                  -0.351,
                  0.265
                ],
                [
                  -0.355,
                  0.27
                ],
                [
                  -0.358,
                  0.274
                ],
                [
                  -0.361,
                  0.277
                ],
                [
                  -0.362,
                  0.279
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": false,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.536,
                  -0.3
                ],
                [
                  0.546,
                  -0.26
                ],
                [
                  0.558,
                  -0.216
                ],
                [
                  0.572,
                  -0.171
                ],
                [
                  0.584,
                  -0.128
                ],
                [
                  0.591,
                  -0.091
                ],
                [
                  0.595,
                  -0.059
                ],
                [
                  0.598,
                  -0.029
                ],
                [
                  0.6,
                  -0.001
                ],
                [
                  0.605,
                  0.028
                ],
                [
                  0.611,
                  0.058
                ],
                [
                  0.618,
                  0.087
                ],
                [
                  0.624,
                  0.115
                ],
                [
                  0.627,
                  0.139
                ],
                [
                  0.627,
                  0.16
                ],
                [
                  0.622,
                  0.177
                ],
                [
                  0.616,
                  0.192
                ],
                [
                  0.608,
                  0.205
                ],
                [
                  0.599,
                  0.217
                ],
                [
                  0.591,
                  0.227
                ],
                [
                  0.582,
                  0.237
                ],
                [
                  0.575,
                  0.247
                ],
                [
                  0.568,
                  0.256
                ],
                [
                  0.562,
                  0.266
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": false,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.274,
                  0.199
                ],
                [
                  0.28,
                  0.204
                ],
                [
                  0.285,
                  0.209
                ],
                [
                  0.29,
                  0.215
                ],
                [
                  0.295,
                  0.222
                ],
                [
                  0.3,
                  0.229
                ],
                [
                  0.304,
                  0.236
                ],
                [
                  0.309,
                  0.243
                ],
                [
                  0.313,
                  0.251
                ],
                [
                  0.318,
                  0.259
                ],
                [
                  0.322,
                  0.267
                ],
                [
                  0.327,
                  0.275
                ],
                [
                  0.331,
                  0.284
                ],
                [
                  0.336,
                  0.292
                ],
                [
                  0.341,
                  0.301
                ],
                [
                  0.347,
                  0.309
                ],
                [
                  0.352,
                  0.318
                ],
                [
                  0.358,
                  0.326
                ],
                [
                  0.364,
                  0.335
                ],
                [
                  0.37,
                  0.343
                ],
                [
                  0.377,
                  0.35
                ],
                [
                  0.384,
                  0.357
                ],
                [
                  0.391,
                  0.364
                ],
                [
                  0.399,
                  0.37
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": false,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.604,
                  0.357
                ],
                [
                  -0.604,
                  0.366
                ],
                [
                  -0.605,
                  0.374
                ],
                [
                  -0.606,
                  0.382
                ],
                [
                  -0.607,
                  0.39
                ],
                [
                  -0.608,
                  0.398
                ],
                [
                  -0.609,
                  0.405
                ],
                [
                  -0.611,
                  0.412
                ],
                [
                  -0.612,
                  0.419
                ],
                [
                  -0.614,
                  0.426
                ],
                [
                  -0.617,
                  0.432
                ],
                [
                  -0.62,
                  0.437
                ],
                [
                  -0.622,
                  0.443
                ],
                [
                  -0.626,
                  0.448
                ],
                [
                  -0.629,
                  0.453
                ],
                [
                  -0.633,
                  0.457
                ],
                [
                  -0.637,
                  0.461
                ],
                [
                  -0.641,
                  0.465
                ],
                [
                  -0.645,
                  0.469
                ],
                [
                  -0.65,
                  0.472
                ],
                [
                  -0.655,
                  0.476
                ],
                [
                  -0.66,
                  0.479
                ],
                [
                  -0.665,
                  0.481
                ],
                [
                  -0.67,
                  0.484
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.439,
                  0.44
                ],
                [
                  0.379,
                  0.367
                ],
                [
                  0.359,
                  0.333
                ],
                [
                  0.353,
                  0.316
                ],
                [
                  0.353,
                  0.306
                ],
                [
                  0.354,
                  0.3
                ],
                [
                  0.357,
                  0.296
                ],
                [
                  0.361,
                  0.293
                ],
                [
                  0.365,
                  0.292
                ],
                [
                  0.37,
                  0.291
                ],
                [
                  0.374,
                  0.291
                ],
                [
                  0.379,
                  0.291
                ],
                [
                  0.384,
                  0.291
                ],
                [
                  0.388,
                  0.291
                ],
                [
                  0.393,
                  0.291
                ],
                [
                  0.398,
                  0.292
                ],
                [
                  0.402,
                  0.292
                ],
                [
                  0.406,
                  0.292
                ],
                [
                  0.41,
                  0.291
                ],
                [
                  0.414,
                  0.291
                ],
                [
                  0.418,
                  0.291
                ],
                [
                  0.422,
                  0.29
                ],
                [
                  0.426,
                  0.289
                ],
                [
                  0.429,
                  0.288
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.417,
                  0.561
                ],
                [
                  -0.458,
                  0.601
                ],
                [
                  -0.498,
                  0.641
                ],
                [
                  -0.539,
                  0.682
                ],
                [
                  -0.579,
                  0.722
                ],
                [
                  -0.62,
                  0.763
                ],
                [
                  -0.66,
                  0.803
                ],
                [
                  -0.701,
                  0.844
                ],
                [
                  -0.741,
                  0.884
                ],
                [
                  -0.782,
                  0.9
                ],
                [
                  -0.822,
                  0.9
                ],
                [
                  -0.863,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": false,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.588,
                  -0.25
                ],
                [
                  0.547,
                  -0.209
                ],
                [
                  0.507,
                  -0.169
                ],
                [
                  0.466,
                  -0.128
                ],
                [
                  0.426,
                  -0.088
                ],
                [
                  0.385,
                  -0.047
                ],
                [
                  0.345,
                  -0.007
                ],
                [
                  0.304,
                  0.033
                ],
                [
                  0.264,
                  0.074
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ],
                [
                  0.223,
                  0.114
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.043,
                  -0.495
                ],
                [
                  0.002,
                  -0.455
                ],
                [
                  -0.038,
                  -0.415
                ],
                [
                  -0.079,
                  -0.374
                ],
                [
                  -0.119,
                  -0.334
                ],
                [
                  -0.16,
                  -0.293
                ],
                [
                  -0.2,
                  -0.253
                ],
                [
                  -0.241,
                  -0.212
                ],
                [
                  -0.281,
                  -0.172
                ],
                [
                  -0.322,
                  -0.132
                ],
                [
                  -0.362,
                  -0.091
                ],
                [
                  -0.403,
                  -0.051
                ],
                [
                  -0.443,
                  -0.01
                ],
                [
                  -0.484,
                  0.03
                ],
                [
                  -0.524,
                  0.07
                ],
                [
                  -0.565,
                  0.111
                ],
                [
                  -0.605,
                  0.151
                ],
                [
                  -0.646,
                  0.192
                ],
                [
                  -0.686,
                  0.232
                ],
                [
                  -0.727,
                  0.272
                ],
                [
                  -0.767,
                  0.313
                ],
                [
                  -0.808,
                  0.353
                ],
                [
                  -0.848,
                  0.394
                ],
                [
                  -0.889,
                  0.434
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.708,
                  0.472
                ],
                [
                  -0.748,
                  0.512
                ],
                [
                  -0.789,
                  0.553
                ],
                [
                  -0.829,
                  0.593
                ],
                [
                  -0.87,
                  0.634
                ],
                [
                  -0.9,
                  0.674
                ],
                [
                  -0.9,
                  0.715
                ],
                [
                  -0.9,
                  0.755
                ],
                [
                  -0.9,
                  0.795
                ],
                [
                  -0.9,
                  0.836
                ],
                [
                  -0.9,
                  0.876
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": false,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.593,
                  0.012
                ],
                [
                  0.552,
                  0.052
                ],
                [
                  0.512,
                  0.093
                ],
                [
                  0.471,
                  0.133
                ],
                [
                  0.431,
                  0.174
                ],
                [
                  0.39,
                  0.214
                ],
                [
                  0.35,
                  0.254
                ],
                [
                  0.309,
                  0.295
                ],
                [
                  0.268,
                  0.335
                ],
                [
                  0.228,
                  0.376
                ],
                [
                  0.187,
                  0.416
                ],
                [
                  0.147,
                  0.456
                ],
                [
                  0.106,
                  0.497
                ],
                [
                  0.066,
                  0.537
                ],
                [
                  0.025,
                  0.578
                ],
                [
                  -0.015,
                  0.618
                ],
                [
                  -0.056,
                  0.658
                ],
                [
                  -0.096,
                  0.699
                ],
                [
                  -0.137,
                  0.739
                ],
                [
                  -0.177,
                  0.779
                ],
                [
                  -0.218,
                  0.82
                ],
                [
                  -0.258,
                  0.86
                ],
                [
                  -0.299,
                  0.9
                ],
                [
                  -0.339,
                  0.9
                ]
              ]
            }
          ]
        },
        "naive_online_ft": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": false,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.149,
                  -0.638
                ],
                [
                  0.153,
                  -0.632
                ],
                [
                  0.157,
                  -0.626
                ],
                [
                  0.161,
                  -0.62
                ],
                [
                  0.166,
                  -0.614
                ],
                [
                  0.17,
                  -0.608
                ],
                [
                  0.174,
                  -0.602
                ],
                [
                  0.178,
                  -0.596
                ],
                [
                  0.183,
                  -0.59
                ],
                [
                  0.187,
                  -0.584
                ],
                [
                  0.191,
                  -0.578
                ],
                [
                  0.195,
                  -0.572
                ],
                [
                  0.2,
                  -0.566
                ],
                [
                  0.204,
                  -0.56
                ],
                [
                  0.208,
                  -0.554
                ],
                [
                  0.212,
                  -0.548
                ],
                [
                  0.217,
                  -0.542
                ],
                [
                  0.221,
                  -0.536
                ],
                [
                  0.225,
                  -0.53
                ],
                [
                  0.229,
                  -0.524
                ],
                [
                  0.234,
                  -0.518
                ],
                [
                  0.238,
                  -0.512
                ],
                [
                  0.242,
                  -0.506
                ],
                [
                  0.246,
                  -0.5
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": false,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.531,
                  -0.333
                ],
                [
                  0.536,
                  -0.327
                ],
                [
                  0.54,
                  -0.321
                ],
                [
                  0.544,
                  -0.315
                ],
                [
                  0.548,
                  -0.309
                ],
                [
                  0.553,
                  -0.303
                ],
                [
                  0.557,
                  -0.297
                ],
                [
                  0.561,
                  -0.291
                ],
                [
                  0.565,
                  -0.285
                ],
                [
                  0.57,
                  -0.279
                ],
                [
                  0.574,
                  -0.273
                ],
                [
                  0.578,
                  -0.267
                ],
                [
                  0.583,
                  -0.261
                ],
                [
                  0.587,
                  -0.255
                ],
                [
                  0.591,
                  -0.249
                ],
                [
                  0.595,
                  -0.243
                ],
                [
                  0.6,
                  -0.237
                ],
                [
                  0.604,
                  -0.231
                ],
                [
                  0.608,
                  -0.225
                ],
                [
                  0.612,
                  -0.219
                ],
                [
                  0.617,
                  -0.213
                ],
                [
                  0.621,
                  -0.207
                ],
                [
                  0.625,
                  -0.201
                ],
                [
                  0.629,
                  -0.195
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": false,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.273,
                  0.201
                ],
                [
                  0.277,
                  0.207
                ],
                [
                  0.281,
                  0.213
                ],
                [
                  0.286,
                  0.219
                ],
                [
                  0.29,
                  0.225
                ],
                [
                  0.294,
                  0.231
                ],
                [
                  0.298,
                  0.237
                ],
                [
                  0.303,
                  0.243
                ],
                [
                  0.307,
                  0.249
                ],
                [
                  0.311,
                  0.255
                ],
                [
                  0.315,
                  0.261
                ],
                [
                  0.32,
                  0.267
                ],
                [
                  0.324,
                  0.273
                ],
                [
                  0.328,
                  0.279
                ],
                [
                  0.332,
                  0.285
                ],
                [
                  0.337,
                  0.291
                ],
                [
                  0.341,
                  0.297
                ],
                [
                  0.345,
                  0.303
                ],
                [
                  0.349,
                  0.309
                ],
                [
                  0.354,
                  0.315
                ],
                [
                  0.358,
                  0.321
                ],
                [
                  0.362,
                  0.327
                ],
                [
                  0.366,
                  0.333
                ],
                [
                  0.371,
                  0.339
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": false,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.599,
                  0.355
                ],
                [
                  -0.594,
                  0.361
                ],
                [
                  -0.59,
                  0.367
                ],
                [
                  -0.586,
                  0.373
                ],
                [
                  -0.582,
                  0.379
                ],
                [
                  -0.577,
                  0.385
                ],
                [
                  -0.573,
                  0.391
                ],
                [
                  -0.569,
                  0.397
                ],
                [
                  -0.565,
                  0.403
                ],
                [
                  -0.56,
                  0.409
                ],
                [
                  -0.556,
                  0.415
                ],
                [
                  -0.552,
                  0.421
                ],
                [
                  -0.547,
                  0.427
                ],
                [
                  -0.543,
                  0.433
                ],
                [
                  -0.539,
                  0.439
                ],
                [
                  -0.535,
                  0.445
                ],
                [
                  -0.53,
                  0.451
                ],
                [
                  -0.526,
                  0.457
                ],
                [
                  -0.522,
                  0.463
                ],
                [
                  -0.518,
                  0.469
                ],
                [
                  -0.513,
                  0.475
                ],
                [
                  -0.509,
                  0.481
                ],
                [
                  -0.505,
                  0.487
                ],
                [
                  -0.501,
                  0.493
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.512,
                  0.531
                ],
                [
                  0.516,
                  0.537
                ],
                [
                  0.52,
                  0.543
                ],
                [
                  0.524,
                  0.549
                ],
                [
                  0.529,
                  0.555
                ],
                [
                  0.533,
                  0.561
                ],
                [
                  0.537,
                  0.567
                ],
                [
                  0.541,
                  0.573
                ],
                [
                  0.546,
                  0.579
                ],
                [
                  0.55,
                  0.585
                ],
                [
                  0.554,
                  0.591
                ],
                [
                  0.559,
                  0.597
                ],
                [
                  0.563,
                  0.603
                ],
                [
                  0.567,
                  0.609
                ],
                [
                  0.571,
                  0.615
                ],
                [
                  0.576,
                  0.621
                ],
                [
                  0.58,
                  0.627
                ],
                [
                  0.584,
                  0.633
                ],
                [
                  0.588,
                  0.639
                ],
                [
                  0.593,
                  0.645
                ],
                [
                  0.597,
                  0.651
                ],
                [
                  0.601,
                  0.657
                ],
                [
                  0.605,
                  0.663
                ],
                [
                  0.61,
                  0.669
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.417,
                  0.562
                ],
                [
                  -0.457,
                  0.603
                ],
                [
                  -0.497,
                  0.644
                ],
                [
                  -0.536,
                  0.685
                ],
                [
                  -0.576,
                  0.727
                ],
                [
                  -0.616,
                  0.768
                ],
                [
                  -0.656,
                  0.809
                ],
                [
                  -0.696,
                  0.85
                ],
                [
                  -0.736,
                  0.892
                ],
                [
                  -0.776,
                  0.9
                ],
                [
                  -0.816,
                  0.9
                ],
                [
                  -0.856,
                  0.9
                ],
                [
                  -0.896,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": false,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.588,
                  -0.249
                ],
                [
                  0.548,
                  -0.207
                ],
                [
                  0.508,
                  -0.166
                ],
                [
                  0.468,
                  -0.125
                ],
                [
                  0.428,
                  -0.084
                ],
                [
                  0.388,
                  -0.042
                ],
                [
                  0.348,
                  -0.001
                ],
                [
                  0.308,
                  0.04
                ],
                [
                  0.268,
                  0.081
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ],
                [
                  0.228,
                  0.123
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.043,
                  -0.494
                ],
                [
                  0.004,
                  -0.453
                ],
                [
                  -0.036,
                  -0.412
                ],
                [
                  -0.076,
                  -0.371
                ],
                [
                  -0.116,
                  -0.329
                ],
                [
                  -0.156,
                  -0.288
                ],
                [
                  -0.196,
                  -0.247
                ],
                [
                  -0.236,
                  -0.206
                ],
                [
                  -0.276,
                  -0.164
                ],
                [
                  -0.316,
                  -0.123
                ],
                [
                  -0.356,
                  -0.082
                ],
                [
                  -0.396,
                  -0.041
                ],
                [
                  -0.436,
                  0.001
                ],
                [
                  -0.476,
                  0.042
                ],
                [
                  -0.516,
                  0.083
                ],
                [
                  -0.556,
                  0.124
                ],
                [
                  -0.596,
                  0.166
                ],
                [
                  -0.636,
                  0.207
                ],
                [
                  -0.676,
                  0.248
                ],
                [
                  -0.716,
                  0.29
                ],
                [
                  -0.756,
                  0.331
                ],
                [
                  -0.796,
                  0.372
                ],
                [
                  -0.836,
                  0.413
                ],
                [
                  -0.876,
                  0.455
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.707,
                  0.473
                ],
                [
                  -0.747,
                  0.514
                ],
                [
                  -0.787,
                  0.555
                ],
                [
                  -0.827,
                  0.597
                ],
                [
                  -0.867,
                  0.638
                ],
                [
                  -0.9,
                  0.679
                ],
                [
                  -0.9,
                  0.721
                ],
                [
                  -0.9,
                  0.762
                ],
                [
                  -0.9,
                  0.803
                ],
                [
                  -0.9,
                  0.844
                ],
                [
                  -0.9,
                  0.886
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": false,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.593,
                  0.013
                ],
                [
                  0.553,
                  0.054
                ],
                [
                  0.513,
                  0.095
                ],
                [
                  0.473,
                  0.137
                ],
                [
                  0.433,
                  0.178
                ],
                [
                  0.393,
                  0.219
                ],
                [
                  0.353,
                  0.261
                ],
                [
                  0.313,
                  0.302
                ],
                [
                  0.273,
                  0.343
                ],
                [
                  0.234,
                  0.384
                ],
                [
                  0.194,
                  0.426
                ],
                [
                  0.154,
                  0.467
                ],
                [
                  0.114,
                  0.508
                ],
                [
                  0.074,
                  0.549
                ],
                [
                  0.034,
                  0.591
                ],
                [
                  -0.006,
                  0.632
                ],
                [
                  -0.046,
                  0.673
                ],
                [
                  -0.086,
                  0.714
                ],
                [
                  -0.126,
                  0.756
                ],
                [
                  -0.166,
                  0.797
                ],
                [
                  -0.206,
                  0.838
                ],
                [
                  -0.246,
                  0.879
                ],
                [
                  -0.286,
                  0.9
                ],
                [
                  -0.326,
                  0.9
                ]
              ]
            }
          ]
        },
        "online_vanilla_sadl": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": false,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.149,
                  -0.64
                ],
                [
                  0.154,
                  -0.635
                ],
                [
                  0.158,
                  -0.63
                ],
                [
                  0.163,
                  -0.625
                ],
                [
                  0.167,
                  -0.62
                ],
                [
                  0.172,
                  -0.616
                ],
                [
                  0.177,
                  -0.611
                ],
                [
                  0.181,
                  -0.606
                ],
                [
                  0.186,
                  -0.601
                ],
                [
                  0.191,
                  -0.597
                ],
                [
                  0.195,
                  -0.592
                ],
                [
                  0.2,
                  -0.587
                ],
                [
                  0.204,
                  -0.582
                ],
                [
                  0.209,
                  -0.577
                ],
                [
                  0.214,
                  -0.573
                ],
                [
                  0.218,
                  -0.568
                ],
                [
                  0.223,
                  -0.563
                ],
                [
                  0.228,
                  -0.558
                ],
                [
                  0.232,
                  -0.553
                ],
                [
                  0.237,
                  -0.549
                ],
                [
                  0.242,
                  -0.544
                ],
                [
                  0.246,
                  -0.539
                ],
                [
                  0.251,
                  -0.534
                ],
                [
                  0.255,
                  -0.529
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": false,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.532,
                  -0.335
                ],
                [
                  0.536,
                  -0.33
                ],
                [
                  0.541,
                  -0.325
                ],
                [
                  0.546,
                  -0.32
                ],
                [
                  0.55,
                  -0.315
                ],
                [
                  0.555,
                  -0.311
                ],
                [
                  0.56,
                  -0.306
                ],
                [
                  0.564,
                  -0.301
                ],
                [
                  0.569,
                  -0.296
                ],
                [
                  0.574,
                  -0.292
                ],
                [
                  0.578,
                  -0.287
                ],
                [
                  0.583,
                  -0.282
                ],
                [
                  0.587,
                  -0.277
                ],
                [
                  0.592,
                  -0.272
                ],
                [
                  0.597,
                  -0.268
                ],
                [
                  0.601,
                  -0.263
                ],
                [
                  0.606,
                  -0.258
                ],
                [
                  0.611,
                  -0.253
                ],
                [
                  0.615,
                  -0.248
                ],
                [
                  0.62,
                  -0.244
                ],
                [
                  0.624,
                  -0.239
                ],
                [
                  0.629,
                  -0.234
                ],
                [
                  0.634,
                  -0.229
                ],
                [
                  0.638,
                  -0.224
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": false,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.273,
                  0.199
                ],
                [
                  0.278,
                  0.204
                ],
                [
                  0.282,
                  0.209
                ],
                [
                  0.287,
                  0.214
                ],
                [
                  0.292,
                  0.218
                ],
                [
                  0.296,
                  0.223
                ],
                [
                  0.301,
                  0.228
                ],
                [
                  0.306,
                  0.233
                ],
                [
                  0.31,
                  0.238
                ],
                [
                  0.315,
                  0.242
                ],
                [
                  0.319,
                  0.247
                ],
                [
                  0.324,
                  0.252
                ],
                [
                  0.329,
                  0.257
                ],
                [
                  0.333,
                  0.262
                ],
                [
                  0.338,
                  0.266
                ],
                [
                  0.343,
                  0.271
                ],
                [
                  0.347,
                  0.276
                ],
                [
                  0.352,
                  0.281
                ],
                [
                  0.357,
                  0.286
                ],
                [
                  0.361,
                  0.29
                ],
                [
                  0.366,
                  0.295
                ],
                [
                  0.37,
                  0.3
                ],
                [
                  0.375,
                  0.305
                ],
                [
                  0.38,
                  0.309
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": false,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.598,
                  0.354
                ],
                [
                  -0.594,
                  0.359
                ],
                [
                  -0.589,
                  0.363
                ],
                [
                  -0.584,
                  0.368
                ],
                [
                  -0.58,
                  0.373
                ],
                [
                  -0.575,
                  0.378
                ],
                [
                  -0.57,
                  0.382
                ],
                [
                  -0.566,
                  0.387
                ],
                [
                  -0.561,
                  0.392
                ],
                [
                  -0.557,
                  0.397
                ],
                [
                  -0.552,
                  0.402
                ],
                [
                  -0.547,
                  0.406
                ],
                [
                  -0.543,
                  0.411
                ],
                [
                  -0.538,
                  0.416
                ],
                [
                  -0.533,
                  0.421
                ],
                [
                  -0.529,
                  0.426
                ],
                [
                  -0.524,
                  0.43
                ],
                [
                  -0.519,
                  0.435
                ],
                [
                  -0.515,
                  0.44
                ],
                [
                  -0.51,
                  0.445
                ],
                [
                  -0.506,
                  0.45
                ],
                [
                  -0.501,
                  0.454
                ],
                [
                  -0.496,
                  0.459
                ],
                [
                  -0.492,
                  0.464
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.512,
                  0.529
                ],
                [
                  0.517,
                  0.534
                ],
                [
                  0.521,
                  0.539
                ],
                [
                  0.526,
                  0.544
                ],
                [
                  0.531,
                  0.549
                ],
                [
                  0.535,
                  0.553
                ],
                [
                  0.54,
                  0.558
                ],
                [
                  0.544,
                  0.563
                ],
                [
                  0.549,
                  0.568
                ],
                [
                  0.554,
                  0.572
                ],
                [
                  0.558,
                  0.577
                ],
                [
                  0.563,
                  0.582
                ],
                [
                  0.568,
                  0.587
                ],
                [
                  0.572,
                  0.592
                ],
                [
                  0.577,
                  0.596
                ],
                [
                  0.582,
                  0.601
                ],
                [
                  0.586,
                  0.606
                ],
                [
                  0.591,
                  0.611
                ],
                [
                  0.595,
                  0.616
                ],
                [
                  0.6,
                  0.62
                ],
                [
                  0.605,
                  0.625
                ],
                [
                  0.609,
                  0.63
                ],
                [
                  0.614,
                  0.635
                ],
                [
                  0.619,
                  0.64
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.416,
                  0.561
                ],
                [
                  -0.455,
                  0.601
                ],
                [
                  -0.494,
                  0.642
                ],
                [
                  -0.533,
                  0.683
                ],
                [
                  -0.572,
                  0.723
                ],
                [
                  -0.611,
                  0.764
                ],
                [
                  -0.65,
                  0.804
                ],
                [
                  -0.689,
                  0.845
                ],
                [
                  -0.729,
                  0.886
                ],
                [
                  -0.768,
                  0.9
                ],
                [
                  -0.807,
                  0.9
                ],
                [
                  -0.846,
                  0.9
                ],
                [
                  -0.885,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": false,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.589,
                  -0.249
                ],
                [
                  0.55,
                  -0.209
                ],
                [
                  0.511,
                  -0.168
                ],
                [
                  0.472,
                  -0.128
                ],
                [
                  0.433,
                  -0.087
                ],
                [
                  0.393,
                  -0.046
                ],
                [
                  0.354,
                  -0.006
                ],
                [
                  0.315,
                  0.035
                ],
                [
                  0.276,
                  0.075
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ],
                [
                  0.237,
                  0.116
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.044,
                  -0.495
                ],
                [
                  0.005,
                  -0.455
                ],
                [
                  -0.034,
                  -0.414
                ],
                [
                  -0.073,
                  -0.373
                ],
                [
                  -0.112,
                  -0.333
                ],
                [
                  -0.151,
                  -0.292
                ],
                [
                  -0.19,
                  -0.252
                ],
                [
                  -0.229,
                  -0.211
                ],
                [
                  -0.269,
                  -0.17
                ],
                [
                  -0.308,
                  -0.13
                ],
                [
                  -0.347,
                  -0.089
                ],
                [
                  -0.386,
                  -0.049
                ],
                [
                  -0.425,
                  -0.008
                ],
                [
                  -0.464,
                  0.033
                ],
                [
                  -0.503,
                  0.073
                ],
                [
                  -0.542,
                  0.114
                ],
                [
                  -0.581,
                  0.154
                ],
                [
                  -0.621,
                  0.195
                ],
                [
                  -0.66,
                  0.236
                ],
                [
                  -0.699,
                  0.276
                ],
                [
                  -0.738,
                  0.317
                ],
                [
                  -0.777,
                  0.357
                ],
                [
                  -0.816,
                  0.398
                ],
                [
                  -0.855,
                  0.438
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.706,
                  0.472
                ],
                [
                  -0.746,
                  0.513
                ],
                [
                  -0.785,
                  0.553
                ],
                [
                  -0.824,
                  0.594
                ],
                [
                  -0.863,
                  0.635
                ],
                [
                  -0.9,
                  0.675
                ],
                [
                  -0.9,
                  0.716
                ],
                [
                  -0.9,
                  0.756
                ],
                [
                  -0.9,
                  0.797
                ],
                [
                  -0.9,
                  0.838
                ],
                [
                  -0.9,
                  0.878
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": false,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.594,
                  0.012
                ],
                [
                  0.555,
                  0.053
                ],
                [
                  0.516,
                  0.093
                ],
                [
                  0.477,
                  0.134
                ],
                [
                  0.438,
                  0.175
                ],
                [
                  0.399,
                  0.215
                ],
                [
                  0.359,
                  0.256
                ],
                [
                  0.32,
                  0.296
                ],
                [
                  0.281,
                  0.337
                ],
                [
                  0.242,
                  0.378
                ],
                [
                  0.203,
                  0.418
                ],
                [
                  0.164,
                  0.459
                ],
                [
                  0.125,
                  0.499
                ],
                [
                  0.086,
                  0.54
                ],
                [
                  0.047,
                  0.581
                ],
                [
                  0.007,
                  0.621
                ],
                [
                  -0.032,
                  0.662
                ],
                [
                  -0.071,
                  0.702
                ],
                [
                  -0.11,
                  0.743
                ],
                [
                  -0.149,
                  0.784
                ],
                [
                  -0.188,
                  0.824
                ],
                [
                  -0.227,
                  0.865
                ],
                [
                  -0.266,
                  0.9
                ],
                [
                  -0.305,
                  0.9
                ]
              ]
            }
          ]
        },
        "online_vanilla_sadl_anchor": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": false,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.132,
                  -0.551
                ],
                [
                  0.108,
                  -0.495
                ],
                [
                  0.082,
                  -0.468
                ],
                [
                  0.057,
                  -0.456
                ],
                [
                  0.035,
                  -0.449
                ],
                [
                  0.019,
                  -0.443
                ],
                [
                  0.009,
                  -0.436
                ],
                [
                  0.004,
                  -0.429
                ],
                [
                  0.002,
                  -0.425
                ],
                [
                  0.002,
                  -0.421
                ],
                [
                  0.001,
                  -0.418
                ],
                [
                  0.001,
                  -0.417
                ],
                [
                  0.001,
                  -0.416
                ],
                [
                  0.001,
                  -0.415
                ],
                [
                  0.001,
                  -0.415
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ],
                [
                  0.001,
                  -0.414
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": false,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.654,
                  -0.301
                ],
                [
                  0.778,
                  -0.267
                ],
                [
                  0.897,
                  -0.227
                ],
                [
                  0.9,
                  -0.176
                ],
                [
                  0.9,
                  -0.127
                ],
                [
                  0.9,
                  -0.085
                ],
                [
                  0.9,
                  -0.051
                ],
                [
                  0.9,
                  -0.028
                ],
                [
                  0.9,
                  -0.014
                ],
                [
                  0.9,
                  -0.007
                ],
                [
                  0.9,
                  -0.004
                ],
                [
                  0.9,
                  -0.003
                ],
                [
                  0.9,
                  -0.002
                ],
                [
                  0.9,
                  -0.002
                ],
                [
                  0.9,
                  -0.002
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ],
                [
                  0.9,
                  -0.001
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": true,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.362,
                  0.05
                ],
                [
                  0.47,
                  -0.092
                ],
                [
                  0.456,
                  -0.246
                ],
                [
                  0.475,
                  -0.404
                ],
                [
                  0.521,
                  -0.557
                ],
                [
                  0.56,
                  -0.703
                ],
                [
                  0.608,
                  -0.819
                ],
                [
                  0.608,
                  -0.881
                ],
                [
                  0.592,
                  -0.887
                ],
                [
                  0.587,
                  -0.894
                ],
                [
                  0.585,
                  -0.898
                ],
                [
                  0.585,
                  -0.899
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ],
                [
                  0.585,
                  -0.9
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": true,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.596,
                  0.22
                ],
                [
                  -0.549,
                  0.108
                ],
                [
                  -0.471,
                  0.04
                ],
                [
                  -0.412,
                  -0.019
                ],
                [
                  -0.386,
                  -0.054
                ],
                [
                  -0.38,
                  -0.072
                ],
                [
                  -0.377,
                  -0.086
                ],
                [
                  -0.375,
                  -0.096
                ],
                [
                  -0.374,
                  -0.104
                ],
                [
                  -0.373,
                  -0.111
                ],
                [
                  -0.373,
                  -0.116
                ],
                [
                  -0.373,
                  -0.12
                ],
                [
                  -0.373,
                  -0.124
                ],
                [
                  -0.372,
                  -0.127
                ],
                [
                  -0.372,
                  -0.129
                ],
                [
                  -0.372,
                  -0.131
                ],
                [
                  -0.372,
                  -0.133
                ],
                [
                  -0.372,
                  -0.134
                ],
                [
                  -0.372,
                  -0.136
                ],
                [
                  -0.372,
                  -0.137
                ],
                [
                  -0.372,
                  -0.138
                ],
                [
                  -0.372,
                  -0.138
                ],
                [
                  -0.372,
                  -0.139
                ],
                [
                  -0.372,
                  -0.139
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.375,
                  0.411
                ],
                [
                  0.252,
                  0.302
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ],
                [
                  0.15,
                  0.206
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": true,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.299,
                  0.465
                ],
                [
                  -0.217,
                  0.414
                ],
                [
                  -0.133,
                  0.364
                ],
                [
                  -0.046,
                  0.316
                ],
                [
                  0.047,
                  0.274
                ],
                [
                  0.14,
                  0.233
                ],
                [
                  0.235,
                  0.195
                ],
                [
                  0.325,
                  0.156
                ],
                [
                  0.403,
                  0.109
                ],
                [
                  0.472,
                  0.063
                ],
                [
                  0.525,
                  0.029
                ],
                [
                  0.531,
                  0.024
                ],
                [
                  0.529,
                  0.026
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ],
                [
                  0.529,
                  0.025
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": true,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.564,
                  -0.143
                ],
                [
                  0.516,
                  0.009
                ],
                [
                  0.485,
                  0.165
                ],
                [
                  0.453,
                  0.316
                ],
                [
                  0.42,
                  0.459
                ],
                [
                  0.362,
                  0.577
                ],
                [
                  0.26,
                  0.589
                ],
                [
                  0.216,
                  0.601
                ],
                [
                  0.199,
                  0.597
                ],
                [
                  0.197,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ],
                [
                  0.196,
                  0.597
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.02,
                  -0.391
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ],
                [
                  -0.04,
                  -0.246
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.577,
                  0.387
                ],
                [
                  -0.484,
                  0.344
                ],
                [
                  -0.388,
                  0.303
                ],
                [
                  -0.292,
                  0.262
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ],
                [
                  -0.198,
                  0.22
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": true,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.487,
                  0.065
                ],
                [
                  0.342,
                  0.158
                ],
                [
                  0.197,
                  0.251
                ],
                [
                  0.052,
                  0.344
                ],
                [
                  -0.095,
                  0.435
                ],
                [
                  -0.245,
                  0.521
                ],
                [
                  -0.397,
                  0.603
                ],
                [
                  -0.549,
                  0.684
                ],
                [
                  -0.691,
                  0.764
                ],
                [
                  -0.807,
                  0.831
                ],
                [
                  -0.78,
                  0.796
                ],
                [
                  -0.792,
                  0.821
                ],
                [
                  -0.782,
                  0.797
                ],
                [
                  -0.79,
                  0.819
                ],
                [
                  -0.783,
                  0.799
                ],
                [
                  -0.789,
                  0.818
                ],
                [
                  -0.783,
                  0.8
                ],
                [
                  -0.789,
                  0.817
                ],
                [
                  -0.784,
                  0.8
                ],
                [
                  -0.788,
                  0.816
                ],
                [
                  -0.784,
                  0.801
                ],
                [
                  -0.788,
                  0.816
                ],
                [
                  -0.784,
                  0.801
                ],
                [
                  -0.788,
                  0.815
                ]
              ]
            }
          ]
        },
        "streamsadl_lora_anchor": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": true,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.093,
                  -0.541
                ],
                [
                  0.026,
                  -0.474
                ],
                [
                  -0.034,
                  -0.42
                ],
                [
                  -0.071,
                  -0.355
                ],
                [
                  -0.146,
                  -0.26
                ],
                [
                  -0.296,
                  -0.237
                ],
                [
                  -0.411,
                  -0.141
                ],
                [
                  -0.416,
                  -0.011
                ],
                [
                  -0.398,
                  0.117
                ],
                [
                  -0.33,
                  0.243
                ],
                [
                  -0.246,
                  0.321
                ],
                [
                  -0.259,
                  0.3
                ],
                [
                  -0.246,
                  0.3
                ],
                [
                  -0.25,
                  0.295
                ],
                [
                  -0.247,
                  0.296
                ],
                [
                  -0.248,
                  0.295
                ],
                [
                  -0.247,
                  0.296
                ],
                [
                  -0.248,
                  0.295
                ],
                [
                  -0.247,
                  0.296
                ],
                [
                  -0.248,
                  0.295
                ],
                [
                  -0.247,
                  0.295
                ],
                [
                  -0.247,
                  0.295
                ],
                [
                  -0.247,
                  0.295
                ],
                [
                  -0.247,
                  0.295
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": true,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.59,
                  -0.265
                ],
                [
                  0.711,
                  -0.344
                ],
                [
                  0.754,
                  -0.271
                ],
                [
                  0.81,
                  -0.218
                ],
                [
                  0.829,
                  -0.157
                ],
                [
                  0.799,
                  -0.083
                ],
                [
                  0.742,
                  0.009
                ],
                [
                  0.697,
                  0.113
                ],
                [
                  0.706,
                  0.219
                ],
                [
                  0.731,
                  0.313
                ],
                [
                  0.804,
                  0.401
                ],
                [
                  0.806,
                  0.417
                ],
                [
                  0.749,
                  0.389
                ],
                [
                  0.752,
                  0.414
                ],
                [
                  0.719,
                  0.403
                ],
                [
                  0.722,
                  0.409
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ],
                [
                  0.718,
                  0.408
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": true,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.347,
                  0.035
                ],
                [
                  0.436,
                  -0.13
                ],
                [
                  0.483,
                  -0.296
                ],
                [
                  0.529,
                  -0.463
                ],
                [
                  0.575,
                  -0.627
                ],
                [
                  0.59,
                  -0.783
                ],
                [
                  0.588,
                  -0.884
                ],
                [
                  0.563,
                  -0.894
                ],
                [
                  0.561,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ],
                [
                  0.562,
                  -0.9
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": false,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.458,
                  0.213
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ],
                [
                  -0.306,
                  0.077
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.401,
                  0.373
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ],
                [
                  0.288,
                  0.226
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.333,
                  0.439
                ],
                [
                  -0.268,
                  0.372
                ],
                [
                  -0.191,
                  0.315
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ],
                [
                  -0.12,
                  0.253
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": true,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.582,
                  -0.134
                ],
                [
                  0.543,
                  0.025
                ],
                [
                  0.502,
                  0.182
                ],
                [
                  0.468,
                  0.337
                ],
                [
                  0.433,
                  0.484
                ],
                [
                  0.383,
                  0.594
                ],
                [
                  0.328,
                  0.648
                ],
                [
                  0.285,
                  0.667
                ],
                [
                  0.251,
                  0.658
                ],
                [
                  0.226,
                  0.65
                ],
                [
                  0.207,
                  0.645
                ],
                [
                  0.192,
                  0.642
                ],
                [
                  0.181,
                  0.64
                ],
                [
                  0.172,
                  0.64
                ],
                [
                  0.165,
                  0.64
                ],
                [
                  0.159,
                  0.64
                ],
                [
                  0.154,
                  0.641
                ],
                [
                  0.149,
                  0.643
                ],
                [
                  0.145,
                  0.644
                ],
                [
                  0.141,
                  0.646
                ],
                [
                  0.138,
                  0.648
                ],
                [
                  0.134,
                  0.65
                ],
                [
                  0.131,
                  0.652
                ],
                [
                  0.128,
                  0.654
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.048,
                  -0.376
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ],
                [
                  0.01,
                  -0.217
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.559,
                  0.395
                ],
                [
                  -0.457,
                  0.353
                ],
                [
                  -0.361,
                  0.308
                ],
                [
                  -0.264,
                  0.264
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ],
                [
                  -0.175,
                  0.214
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": true,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.552,
                  0.114
                ],
                [
                  0.47,
                  0.255
                ],
                [
                  0.385,
                  0.395
                ],
                [
                  0.299,
                  0.534
                ],
                [
                  0.201,
                  0.666
                ],
                [
                  0.089,
                  0.787
                ],
                [
                  -0.03,
                  0.9
                ],
                [
                  -0.171,
                  0.9
                ],
                [
                  -0.303,
                  0.9
                ],
                [
                  -0.431,
                  0.9
                ],
                [
                  -0.551,
                  0.9
                ],
                [
                  -0.656,
                  0.9
                ],
                [
                  -0.751,
                  0.9
                ],
                [
                  -0.808,
                  0.9
                ],
                [
                  -0.833,
                  0.892
                ],
                [
                  -0.84,
                  0.887
                ],
                [
                  -0.841,
                  0.883
                ],
                [
                  -0.838,
                  0.879
                ],
                [
                  -0.833,
                  0.873
                ],
                [
                  -0.825,
                  0.863
                ],
                [
                  -0.813,
                  0.85
                ],
                [
                  -0.8,
                  0.837
                ],
                [
                  -0.79,
                  0.829
                ],
                [
                  -0.784,
                  0.826
                ]
              ]
            }
          ]
        },
        "streamsadl_ft_anchor": {
          "env_a": [
            {
              "start": [
                0.144,
                -0.644
              ],
              "goal": [
                -0.254,
                0.355
              ],
              "reached": false,
              "path": [
                [
                  0.144,
                  -0.644
                ],
                [
                  0.098,
                  -0.609
                ],
                [
                  0.036,
                  -0.593
                ],
                [
                  -0.033,
                  -0.586
                ],
                [
                  -0.081,
                  -0.574
                ],
                [
                  -0.087,
                  -0.556
                ],
                [
                  -0.091,
                  -0.55
                ],
                [
                  -0.092,
                  -0.547
                ],
                [
                  -0.093,
                  -0.546
                ],
                [
                  -0.093,
                  -0.546
                ],
                [
                  -0.093,
                  -0.546
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ],
                [
                  -0.093,
                  -0.545
                ]
              ]
            },
            {
              "start": [
                0.527,
                -0.339
              ],
              "goal": [
                0.737,
                0.406
              ],
              "reached": true,
              "path": [
                [
                  0.527,
                  -0.339
                ],
                [
                  0.63,
                  -0.245
                ],
                [
                  0.722,
                  -0.168
                ],
                [
                  0.809,
                  -0.096
                ],
                [
                  0.822,
                  -0.048
                ],
                [
                  0.829,
                  -0.004
                ],
                [
                  0.837,
                  0.038
                ],
                [
                  0.843,
                  0.077
                ],
                [
                  0.847,
                  0.113
                ],
                [
                  0.842,
                  0.143
                ],
                [
                  0.825,
                  0.164
                ],
                [
                  0.805,
                  0.183
                ],
                [
                  0.785,
                  0.203
                ],
                [
                  0.767,
                  0.222
                ],
                [
                  0.753,
                  0.239
                ],
                [
                  0.742,
                  0.256
                ],
                [
                  0.735,
                  0.271
                ],
                [
                  0.729,
                  0.284
                ],
                [
                  0.725,
                  0.295
                ],
                [
                  0.721,
                  0.303
                ],
                [
                  0.718,
                  0.31
                ],
                [
                  0.716,
                  0.315
                ],
                [
                  0.714,
                  0.319
                ],
                [
                  0.713,
                  0.322
                ],
                [
                  0.711,
                  0.325
                ]
              ]
            },
            {
              "start": [
                0.269,
                0.195
              ],
              "goal": [
                0.578,
                -0.865
              ],
              "reached": true,
              "path": [
                [
                  0.269,
                  0.195
                ],
                [
                  0.343,
                  0.075
                ],
                [
                  0.419,
                  -0.049
                ],
                [
                  0.475,
                  -0.18
                ],
                [
                  0.499,
                  -0.303
                ],
                [
                  0.541,
                  -0.423
                ],
                [
                  0.57,
                  -0.532
                ],
                [
                  0.582,
                  -0.63
                ],
                [
                  0.604,
                  -0.723
                ],
                [
                  0.62,
                  -0.82
                ],
                [
                  0.607,
                  -0.895
                ],
                [
                  0.582,
                  -0.9
                ],
                [
                  0.574,
                  -0.9
                ],
                [
                  0.573,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ],
                [
                  0.572,
                  -0.9
                ]
              ]
            },
            {
              "start": [
                -0.603,
                0.349
              ],
              "goal": [
                -0.305,
                -0.24
              ],
              "reached": false,
              "path": [
                [
                  -0.603,
                  0.349
                ],
                [
                  -0.634,
                  0.269
                ],
                [
                  -0.612,
                  0.245
                ],
                [
                  -0.599,
                  0.221
                ],
                [
                  -0.585,
                  0.202
                ],
                [
                  -0.571,
                  0.186
                ],
                [
                  -0.556,
                  0.171
                ],
                [
                  -0.538,
                  0.16
                ],
                [
                  -0.517,
                  0.15
                ],
                [
                  -0.492,
                  0.141
                ],
                [
                  -0.464,
                  0.132
                ],
                [
                  -0.435,
                  0.118
                ],
                [
                  -0.406,
                  0.098
                ],
                [
                  -0.377,
                  0.072
                ],
                [
                  -0.356,
                  0.045
                ],
                [
                  -0.341,
                  0.026
                ],
                [
                  -0.33,
                  0.014
                ],
                [
                  -0.321,
                  0.005
                ],
                [
                  -0.313,
                  -0.001
                ],
                [
                  -0.306,
                  -0.005
                ],
                [
                  -0.301,
                  -0.008
                ],
                [
                  -0.296,
                  -0.01
                ],
                [
                  -0.292,
                  -0.011
                ],
                [
                  -0.29,
                  -0.011
                ],
                [
                  -0.288,
                  -0.012
                ]
              ]
            },
            {
              "start": [
                0.507,
                0.525
              ],
              "goal": [
                -0.206,
                -0.596
              ],
              "reached": false,
              "path": [
                [
                  0.507,
                  0.525
                ],
                [
                  0.411,
                  0.467
                ],
                [
                  0.337,
                  0.421
                ],
                [
                  0.282,
                  0.381
                ],
                [
                  0.235,
                  0.345
                ],
                [
                  0.191,
                  0.312
                ],
                [
                  0.142,
                  0.278
                ],
                [
                  0.07,
                  0.242
                ],
                [
                  -0.044,
                  0.212
                ],
                [
                  -0.17,
                  0.205
                ],
                [
                  -0.286,
                  0.233
                ],
                [
                  -0.388,
                  0.225
                ],
                [
                  -0.464,
                  0.183
                ],
                [
                  -0.498,
                  0.166
                ],
                [
                  -0.511,
                  0.167
                ],
                [
                  -0.521,
                  0.171
                ],
                [
                  -0.53,
                  0.176
                ],
                [
                  -0.539,
                  0.18
                ],
                [
                  -0.547,
                  0.184
                ],
                [
                  -0.554,
                  0.187
                ],
                [
                  -0.561,
                  0.19
                ],
                [
                  -0.566,
                  0.193
                ],
                [
                  -0.57,
                  0.195
                ],
                [
                  -0.574,
                  0.196
                ],
                [
                  -0.577,
                  0.198
                ]
              ]
            }
          ],
          "env_b": [
            {
              "start": [
                -0.377,
                0.52
              ],
              "goal": [
                0.544,
                0.043
              ],
              "reached": false,
              "path": [
                [
                  -0.377,
                  0.52
                ],
                [
                  -0.419,
                  0.554
                ],
                [
                  -0.462,
                  0.587
                ],
                [
                  -0.504,
                  0.62
                ],
                [
                  -0.547,
                  0.653
                ],
                [
                  -0.59,
                  0.687
                ],
                [
                  -0.632,
                  0.72
                ],
                [
                  -0.675,
                  0.753
                ],
                [
                  -0.717,
                  0.786
                ],
                [
                  -0.76,
                  0.82
                ],
                [
                  -0.802,
                  0.853
                ],
                [
                  -0.845,
                  0.886
                ],
                [
                  -0.888,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.628,
                -0.29
              ],
              "goal": [
                0.222,
                0.606
              ],
              "reached": false,
              "path": [
                [
                  0.628,
                  -0.29
                ],
                [
                  0.586,
                  -0.257
                ],
                [
                  0.543,
                  -0.223
                ],
                [
                  0.5,
                  -0.19
                ],
                [
                  0.458,
                  -0.157
                ],
                [
                  0.415,
                  -0.124
                ],
                [
                  0.373,
                  -0.09
                ],
                [
                  0.33,
                  -0.057
                ],
                [
                  0.287,
                  -0.024
                ],
                [
                  0.245,
                  0.009
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ],
                [
                  0.202,
                  0.043
                ]
              ]
            },
            {
              "start": [
                0.083,
                -0.536
              ],
              "goal": [
                -0.399,
                0.551
              ],
              "reached": false,
              "path": [
                [
                  0.083,
                  -0.536
                ],
                [
                  0.041,
                  -0.502
                ],
                [
                  -0.002,
                  -0.469
                ],
                [
                  -0.044,
                  -0.436
                ],
                [
                  -0.087,
                  -0.403
                ],
                [
                  -0.129,
                  -0.369
                ],
                [
                  -0.172,
                  -0.336
                ],
                [
                  -0.215,
                  -0.303
                ],
                [
                  -0.257,
                  -0.27
                ],
                [
                  -0.3,
                  -0.236
                ],
                [
                  -0.342,
                  -0.203
                ],
                [
                  -0.385,
                  -0.17
                ],
                [
                  -0.428,
                  -0.137
                ],
                [
                  -0.47,
                  -0.103
                ],
                [
                  -0.513,
                  -0.07
                ],
                [
                  -0.555,
                  -0.037
                ],
                [
                  -0.598,
                  -0.004
                ],
                [
                  -0.641,
                  0.03
                ],
                [
                  -0.683,
                  0.063
                ],
                [
                  -0.726,
                  0.096
                ],
                [
                  -0.768,
                  0.129
                ],
                [
                  -0.811,
                  0.163
                ],
                [
                  -0.854,
                  0.196
                ],
                [
                  -0.896,
                  0.229
                ],
                [
                  -0.9,
                  0.262
                ]
              ]
            },
            {
              "start": [
                -0.667,
                0.432
              ],
              "goal": [
                0.63,
                -0.208
              ],
              "reached": false,
              "path": [
                [
                  -0.667,
                  0.432
                ],
                [
                  -0.71,
                  0.465
                ],
                [
                  -0.753,
                  0.498
                ],
                [
                  -0.795,
                  0.531
                ],
                [
                  -0.838,
                  0.565
                ],
                [
                  -0.88,
                  0.598
                ],
                [
                  -0.9,
                  0.631
                ],
                [
                  -0.9,
                  0.664
                ],
                [
                  -0.9,
                  0.698
                ],
                [
                  -0.9,
                  0.731
                ],
                [
                  -0.9,
                  0.764
                ],
                [
                  -0.9,
                  0.797
                ],
                [
                  -0.9,
                  0.831
                ],
                [
                  -0.9,
                  0.864
                ],
                [
                  -0.9,
                  0.897
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ],
                [
                  -0.9,
                  0.9
                ]
              ]
            },
            {
              "start": [
                0.633,
                -0.028
              ],
              "goal": [
                -0.755,
                0.804
              ],
              "reached": false,
              "path": [
                [
                  0.633,
                  -0.028
                ],
                [
                  0.591,
                  0.005
                ],
                [
                  0.548,
                  0.038
                ],
                [
                  0.505,
                  0.071
                ],
                [
                  0.463,
                  0.105
                ],
                [
                  0.42,
                  0.138
                ],
                [
                  0.378,
                  0.171
                ],
                [
                  0.335,
                  0.204
                ],
                [
                  0.293,
                  0.238
                ],
                [
                  0.25,
                  0.271
                ],
                [
                  0.207,
                  0.304
                ],
                [
                  0.165,
                  0.337
                ],
                [
                  0.122,
                  0.371
                ],
                [
                  0.08,
                  0.404
                ],
                [
                  0.037,
                  0.437
                ],
                [
                  -0.006,
                  0.47
                ],
                [
                  -0.048,
                  0.504
                ],
                [
                  -0.091,
                  0.537
                ],
                [
                  -0.133,
                  0.57
                ],
                [
                  -0.176,
                  0.603
                ],
                [
                  -0.219,
                  0.637
                ],
                [
                  -0.261,
                  0.67
                ],
                [
                  -0.304,
                  0.703
                ],
                [
                  -0.346,
                  0.736
                ],
                [
                  -0.389,
                  0.77
                ]
              ]
            }
          ]
        }
      }
    },
    "part_3b_elapsed_sec": 114.89
  },
  "bench4": {
    "benchmark": "Bench 4: Apple M4 PyTorch CPU vs MPS vs Native MLX",
    "hardware": "Apple M4 (24 GB Unified Memory)",
    "regularizer_step": [
      {
        "dim": 32,
        "batch": 4,
        "pytorch_cpu_ms": 0.752,
        "pytorch_mps_ms": 5.007,
        "mlx_ms": 1.954,
        "mlx_speedup_vs_mps": 2.56,
        "mlx_speedup_vs_cpu": 0.38
      },
      {
        "dim": 32,
        "batch": 16,
        "pytorch_cpu_ms": 0.76,
        "pytorch_mps_ms": 5.056,
        "mlx_ms": 2.033,
        "mlx_speedup_vs_mps": 2.49,
        "mlx_speedup_vs_cpu": 0.37
      },
      {
        "dim": 32,
        "batch": 64,
        "pytorch_cpu_ms": 0.788,
        "pytorch_mps_ms": 5.1,
        "mlx_ms": 1.942,
        "mlx_speedup_vs_mps": 2.63,
        "mlx_speedup_vs_cpu": 0.41
      },
      {
        "dim": 64,
        "batch": 4,
        "pytorch_cpu_ms": 0.906,
        "pytorch_mps_ms": 6.026,
        "mlx_ms": 2.074,
        "mlx_speedup_vs_mps": 2.91,
        "mlx_speedup_vs_cpu": 0.44
      },
      {
        "dim": 64,
        "batch": 16,
        "pytorch_cpu_ms": 0.92,
        "pytorch_mps_ms": 6.047,
        "mlx_ms": 2.009,
        "mlx_speedup_vs_mps": 3.01,
        "mlx_speedup_vs_cpu": 0.46
      },
      {
        "dim": 64,
        "batch": 64,
        "pytorch_cpu_ms": 0.92,
        "pytorch_mps_ms": 5.947,
        "mlx_ms": 1.977,
        "mlx_speedup_vs_mps": 3.01,
        "mlx_speedup_vs_cpu": 0.47
      },
      {
        "dim": 128,
        "batch": 4,
        "pytorch_cpu_ms": 1.434,
        "pytorch_mps_ms": 7.633,
        "mlx_ms": 2.177,
        "mlx_speedup_vs_mps": 3.51,
        "mlx_speedup_vs_cpu": 0.66
      },
      {
        "dim": 128,
        "batch": 16,
        "pytorch_cpu_ms": 1.526,
        "pytorch_mps_ms": 6.943,
        "mlx_ms": 2.149,
        "mlx_speedup_vs_mps": 3.23,
        "mlx_speedup_vs_cpu": 0.71
      },
      {
        "dim": 128,
        "batch": 64,
        "pytorch_cpu_ms": 1.469,
        "pytorch_mps_ms": 6.911,
        "mlx_ms": 2.143,
        "mlx_speedup_vs_mps": 3.23,
        "mlx_speedup_vs_cpu": 0.69
      }
    ],
    "end_to_end_jepa_step": [
      {
        "model_scale": "Compact (0.3M)",
        "hidden": 256,
        "batch": 4,
        "dim": 64,
        "pytorch_cpu_ms": 1.776,
        "pytorch_mps_ms": 8.263,
        "mlx_ms": 2.681,
        "mlx_speedup_vs_mps": 3.08,
        "mlx_speedup_vs_cpu": 0.66
      },
      {
        "model_scale": "Compact (0.3M)",
        "hidden": 256,
        "batch": 16,
        "dim": 64,
        "pytorch_cpu_ms": 1.822,
        "pytorch_mps_ms": 8.286,
        "mlx_ms": 2.614,
        "mlx_speedup_vs_mps": 3.17,
        "mlx_speedup_vs_cpu": 0.7
      },
      {
        "model_scale": "Compact (0.3M)",
        "hidden": 256,
        "batch": 64,
        "dim": 64,
        "pytorch_cpu_ms": 2.132,
        "pytorch_mps_ms": 8.258,
        "mlx_ms": 2.702,
        "mlx_speedup_vs_mps": 3.06,
        "mlx_speedup_vs_cpu": 0.79
      },
      {
        "model_scale": "Compact (0.3M)",
        "hidden": 256,
        "batch": 128,
        "dim": 64,
        "pytorch_cpu_ms": 2.355,
        "pytorch_mps_ms": 7.959,
        "mlx_ms": 2.78,
        "mlx_speedup_vs_mps": 2.86,
        "mlx_speedup_vs_cpu": 0.85
      },
      {
        "model_scale": "Medium (4.2M)",
        "hidden": 1024,
        "batch": 4,
        "dim": 64,
        "pytorch_cpu_ms": 5.303,
        "pytorch_mps_ms": 9.46,
        "mlx_ms": 4.018,
        "mlx_speedup_vs_mps": 2.35,
        "mlx_speedup_vs_cpu": 1.32
      },
      {
        "model_scale": "Medium (4.2M)",
        "hidden": 1024,
        "batch": 16,
        "dim": 64,
        "pytorch_cpu_ms": 5.466,
        "pytorch_mps_ms": 9.404,
        "mlx_ms": 4.007,
        "mlx_speedup_vs_mps": 2.35,
        "mlx_speedup_vs_cpu": 1.36
      },
      {
        "model_scale": "Medium (4.2M)",
        "hidden": 1024,
        "batch": 64,
        "dim": 64,
        "pytorch_cpu_ms": 6.339,
        "pytorch_mps_ms": 9.843,
        "mlx_ms": 4.23,
        "mlx_speedup_vs_mps": 2.33,
        "mlx_speedup_vs_cpu": 1.5
      },
      {
        "model_scale": "Medium (4.2M)",
        "hidden": 1024,
        "batch": 128,
        "dim": 64,
        "pytorch_cpu_ms": 7.509,
        "pytorch_mps_ms": 9.063,
        "mlx_ms": 4.642,
        "mlx_speedup_vs_mps": 1.95,
        "mlx_speedup_vs_cpu": 1.62
      }
    ]
  },
  "bench5": {
    "benchmark": "Bench 5: NVIDIA CUDA Parity, AMP (fp32/bf16/fp16) & High-D (D=128..512)",
    "gpu_name": "Tesla T4",
    "vram_gb": 14.6,
    "torch_version": "2.14.1+cu130",
    "cuda_version": "13.0",
    "tests_run": 13,
    "tests_passed": true,
    "elapsed_sec": 60.0,
    "amp_stability": {
      "fp32": {
        "steps": 120,
        "nan_or_inf_steps": 0,
        "passed": true,
        "max_grad_norm": 5.634,
        "final_loss": 0.1217,
        "final_supply_k": 0.4473,
        "final_demand_q": 0.4324,
        "eval_rankme_h": 116.61,
        "eval_rankme_z": 67.63,
        "eval_dead_z_pct": 0.0,
        "elapsed_sec": 3.52
      },
      "bf16": {
        "steps": 120,
        "nan_or_inf_steps": 0,
        "passed": true,
        "max_grad_norm": 5.565,
        "final_loss": 0.1172,
        "final_supply_k": 0.4361,
        "final_demand_q": 0.4481,
        "eval_rankme_h": 116.86,
        "eval_rankme_z": 60.49,
        "eval_dead_z_pct": 0.0,
        "elapsed_sec": 1.62
      },
      "fp16": {
        "steps": 120,
        "nan_or_inf_steps": 0,
        "passed": true,
        "max_grad_norm": 5.555,
        "final_loss": 0.1348,
        "final_supply_k": 0.4329,
        "final_demand_q": 0.3977,
        "eval_rankme_h": 113.93,
        "eval_rankme_z": 58.98,
        "eval_dead_z_pct": 0.0,
        "elapsed_sec": 1.71
      }
    },
    "highd_scaling": {
      "regularizer_speed": [
        {
          "dim": 128,
          "batch": 4,
          "streamsadl_ms": 9.392,
          "vanillasadl_ms": 6.824,
          "speedup_vs_vanilla": 0.73
        },
        {
          "dim": 128,
          "batch": 16,
          "streamsadl_ms": 9.719,
          "vanillasadl_ms": 7.789,
          "speedup_vs_vanilla": 0.8
        },
        {
          "dim": 128,
          "batch": 64,
          "streamsadl_ms": 11.933,
          "vanillasadl_ms": 8.404,
          "speedup_vs_vanilla": 0.7
        },
        {
          "dim": 128,
          "batch": 256,
          "streamsadl_ms": 10.691,
          "vanillasadl_ms": 9.143,
          "speedup_vs_vanilla": 0.86
        },
        {
          "dim": 256,
          "batch": 4,
          "streamsadl_ms": 12.847,
          "vanillasadl_ms": 7.945,
          "speedup_vs_vanilla": 0.62
        },
        {
          "dim": 256,
          "batch": 16,
          "streamsadl_ms": 10.19,
          "vanillasadl_ms": 7.979,
          "speedup_vs_vanilla": 0.78
        },
        {
          "dim": 256,
          "batch": 64,
          "streamsadl_ms": 10.44,
          "vanillasadl_ms": 8.166,
          "speedup_vs_vanilla": 0.78
        },
        {
          "dim": 256,
          "batch": 256,
          "streamsadl_ms": 10.223,
          "vanillasadl_ms": 7.734,
          "speedup_vs_vanilla": 0.76
        },
        {
          "dim": 512,
          "batch": 4,
          "streamsadl_ms": 16.952,
          "vanillasadl_ms": 13.039,
          "speedup_vs_vanilla": 0.77
        },
        {
          "dim": 512,
          "batch": 16,
          "streamsadl_ms": 16.664,
          "vanillasadl_ms": 12.71,
          "speedup_vs_vanilla": 0.76
        },
        {
          "dim": 512,
          "batch": 64,
          "streamsadl_ms": 16.772,
          "vanillasadl_ms": 12.95,
          "speedup_vs_vanilla": 0.77
        },
        {
          "dim": 512,
          "batch": 256,
          "streamsadl_ms": 16.788,
          "vanillasadl_ms": 12.677,
          "speedup_vs_vanilla": 0.76
        }
      ],
      "e2e_4_2m_speed": [
        {
          "model_scale": "Medium (4.2M)",
          "batch": 4,
          "cuda_ms": 14.22
        },
        {
          "model_scale": "Medium (4.2M)",
          "batch": 16,
          "cuda_ms": 14.549
        },
        {
          "model_scale": "Medium (4.2M)",
          "batch": 64,
          "cuda_ms": 12.134
        },
        {
          "model_scale": "Medium (4.2M)",
          "batch": 128,
          "cuda_ms": 10.965
        }
      ],
      "highd_d256_b16_quality": {
        "vanilla_sadl": {
          "dim": 256,
          "batch": 16,
          "r2_mean": 0.9524,
          "r2_std": 0.0007,
          "rankme_h_mean": 74.58,
          "rankme_h_std": 0.53
        },
        "streamsadl_exact": {
          "dim": 256,
          "batch": 16,
          "r2_mean": 0.961,
          "r2_std": 0.0008,
          "rankme_h_mean": 102.4,
          "rankme_h_std": 0.97
        }
      }
    }
  },
  "bench6": {
    "benchmark": "Bench 6 v2: Official DavidSunok/SADL tworoom.h5 + Pre-LN ViT-tiny (192-2048-192) on NVIDIA CUDA",
    "version": "v2_preln_amplitude_gated",
    "gpu_name": "Tesla T4",
    "img_size": 112,
    "patch_size": 14,
    "embed_dim": 192,
    "projector_hidden": 2048,
    "seq_len": 4,
    "frameskip": 5,
    "elapsed_sec": 262.49,
    "small_batch_N16": {
      "bn_no_sadl": {
        "batch_clips": 4,
        "frames_per_step": 16,
        "steps": 420,
        "elapsed_sec": 13.74,
        "ms_per_step": 32.71,
        "peak_vram_gb": 0.13,
        "bn_drift_sd": 12.4282,
        "pre_bn_std_median": 0.00133,
        "raw_act_mse": 0.9511,
        "recal_act_mse": 0.3481,
        "raw_norm_pred_mse": 0.3649,
        "pos_r2_h": -5.8551,
        "pos_r2_z_raw": -5.8055,
        "pos_r2_z_recal": -5.8031,
        "gated_rankme_h": 15.33,
        "gated_rankme_z": 9.97,
        "raw_rankme_h": 15.33,
        "raw_rankme_z": 9.97,
        "dead_h_pct": 1.56,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.0023,
        "std_z_mean": 0.4299,
        "amplitude_valid": true
      },
      "bn_vanilla_sadl": {
        "batch_clips": 4,
        "frames_per_step": 16,
        "steps": 420,
        "elapsed_sec": 18.31,
        "ms_per_step": 43.6,
        "peak_vram_gb": 0.18,
        "bn_drift_sd": 0.1244,
        "pre_bn_std_median": 0.56534,
        "raw_act_mse": 0.8038,
        "recal_act_mse": 0.8059,
        "raw_norm_pred_mse": 0.752,
        "pos_r2_h": -6.19,
        "pos_r2_z_raw": -6.1357,
        "pos_r2_z_recal": -6.1432,
        "gated_rankme_h": 27.9,
        "gated_rankme_z": 45.72,
        "raw_rankme_h": 27.9,
        "raw_rankme_z": 45.72,
        "dead_h_pct": 0.0,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.766,
        "std_z_mean": 0.4267,
        "amplitude_valid": true
      },
      "gauge_locked_streamsadl": {
        "batch_clips": 4,
        "frames_per_step": 16,
        "steps": 420,
        "elapsed_sec": 17.13,
        "ms_per_step": 40.77,
        "peak_vram_gb": 0.18,
        "bn_drift_sd": 0.0,
        "pre_bn_std_median": 0.0,
        "raw_act_mse": 0.9215,
        "recal_act_mse": 0.9215,
        "raw_norm_pred_mse": 1.169,
        "pos_r2_h": -6.2715,
        "pos_r2_z_raw": -6.2544,
        "pos_r2_z_recal": -6.2544,
        "gated_rankme_h": 50.43,
        "gated_rankme_z": 64.86,
        "raw_rankme_h": 50.43,
        "raw_rankme_z": 64.86,
        "dead_h_pct": 0.0,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.789,
        "std_z_mean": 0.4204,
        "amplitude_valid": true
      }
    },
    "mid_batch_N64": {
      "bn_no_sadl": {
        "batch_clips": 16,
        "frames_per_step": 64,
        "steps": 380,
        "elapsed_sec": 19.59,
        "ms_per_step": 51.54,
        "peak_vram_gb": 0.31,
        "bn_drift_sd": 14.675,
        "pre_bn_std_median": 0.00308,
        "raw_act_mse": 0.9409,
        "recal_act_mse": 0.1333,
        "raw_norm_pred_mse": 0.4078,
        "pos_r2_h": -5.611,
        "pos_r2_z_raw": -5.646,
        "pos_r2_z_recal": -5.6783,
        "gated_rankme_h": 15.03,
        "gated_rankme_z": 14.49,
        "raw_rankme_h": 15.03,
        "raw_rankme_z": 14.49,
        "dead_h_pct": 0.0,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.0057,
        "std_z_mean": 0.3469,
        "amplitude_valid": true
      },
      "bn_vanilla_sadl": {
        "batch_clips": 16,
        "frames_per_step": 64,
        "steps": 380,
        "elapsed_sec": 23.25,
        "ms_per_step": 61.18,
        "peak_vram_gb": 0.35,
        "bn_drift_sd": 0.1898,
        "pre_bn_std_median": 0.63963,
        "raw_act_mse": 0.3504,
        "recal_act_mse": 0.3366,
        "raw_norm_pred_mse": 0.327,
        "pos_r2_h": -6.0222,
        "pos_r2_z_raw": -6.029,
        "pos_r2_z_recal": -5.9966,
        "gated_rankme_h": 61.65,
        "gated_rankme_z": 55.56,
        "raw_rankme_h": 61.65,
        "raw_rankme_z": 55.56,
        "dead_h_pct": 0.0,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.9385,
        "std_z_mean": 0.5666,
        "amplitude_valid": true
      },
      "gauge_locked_streamsadl": {
        "batch_clips": 16,
        "frames_per_step": 64,
        "steps": 380,
        "elapsed_sec": 24.74,
        "ms_per_step": 65.11,
        "peak_vram_gb": 0.35,
        "bn_drift_sd": 0.0,
        "pre_bn_std_median": 0.0,
        "raw_act_mse": 0.5626,
        "recal_act_mse": 0.5626,
        "raw_norm_pred_mse": 0.7973,
        "pos_r2_h": -6.2645,
        "pos_r2_z_raw": -6.253,
        "pos_r2_z_recal": -6.253,
        "gated_rankme_h": 64.15,
        "gated_rankme_z": 90.64,
        "raw_rankme_h": 64.15,
        "raw_rankme_z": 90.64,
        "dead_h_pct": 0.0,
        "dead_z_pct": 0.0,
        "std_h_mean": 0.8887,
        "std_z_mean": 0.5493,
        "amplitude_valid": true
      }
    }
  },
  "bench7": {
    "benchmark": "Bench 7: BlockDiagonalStreamSADL Scaling (D=512..4096) & Periodic Rotation",
    "device": "cpu",
    "speed_and_memory": [
      {
        "dim": 512,
        "num_groups": 4,
        "block_dim": 128,
        "batch": 16,
        "dense_ms": 11.32,
        "blockdiag_ms": 5.68,
        "speedup_vs_dense": 1.99,
        "dense_cov_mb": 3.0,
        "blockdiag_cov_mb": 0.75,
        "mem_reduction_x": 4.0
      },
      {
        "dim": 1024,
        "num_groups": 8,
        "block_dim": 128,
        "batch": 16,
        "dense_ms": 72.8,
        "blockdiag_ms": 10.69,
        "speedup_vs_dense": 6.81,
        "dense_cov_mb": 12.0,
        "blockdiag_cov_mb": 1.5,
        "mem_reduction_x": 8.0
      },
      {
        "dim": 2048,
        "num_groups": 16,
        "block_dim": 128,
        "batch": 16,
        "dense_ms": null,
        "blockdiag_ms": 13.31,
        "speedup_vs_dense": null,
        "dense_cov_mb": 48.0,
        "blockdiag_cov_mb": 3.0,
        "mem_reduction_x": 16.0
      },
      {
        "dim": 4096,
        "num_groups": 32,
        "block_dim": 128,
        "batch": 16,
        "dense_ms": null,
        "blockdiag_ms": 29.28,
        "speedup_vs_dense": null,
        "dense_cov_mb": 192.0,
        "blockdiag_cov_mb": 6.0,
        "mem_reduction_x": 32.0
      }
    ],
    "cross_block_decorrelation_d512": {
      "dim": 512,
      "batch": 16,
      "num_groups": 8,
      "steps": 180,
      "rotations": 12,
      "init_gated_rankme_h": 31.93,
      "final_gated_rankme_h": 151.68,
      "init_gated_rankme_z": 31.77,
      "final_gated_rankme_z": 68.0,
      "final_dead_h_pct": 0.0,
      "final_dead_z_pct": 0.0,
      "global_off_diag_corr_rms": 0.4469
    }
  }
};
