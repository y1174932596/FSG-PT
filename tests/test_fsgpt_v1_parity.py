"""Bit-exact parity, causality, cross-city transfer, and real-checkpoint tests for FSG-PT v1.0.0."""

from __future__ import annotations

import gc
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from basicts.models.DoP import (
    R07CachedForecastConfig,
    R07CachedForecastForForecasting,
    R07PretrainConfig,
    R07PretrainForForecasting,
)
from basicts.models.DoP.arch.dop_arch import _assemble_3ch
from basicts.models.FSGPT import (
    MODEL_ID,
    MODEL_VERSION,
    SOURCE_ARCHIVE_COMMIT,
    FSGPTCachedForecastConfig,
    FSGPTCachedForecastForForecasting,
    FSGPTPretrainConfig,
    FSGPTPretrainForForecasting,
    load_fsgpt_stage1_state_dict,
    validate_coprime_stride,
)

PAPER_PROJECT_ROOT = Path(__file__).resolve().parents[3] / "paper-project"
REAL_STAGE1_CKPTS = {
    "PEMS08": PAPER_PROJECT_ROOT
    / "experiments/025-r07_v31_and_l2_conflict_gate/raw_logs/remote_final/cloud-gpu/full_runs"
    / "p01_pems08_v31_3L_lite_s1_pre/9ea04f16ed9b54c0b08d4433ca72cb48/R07PretrainForForecasting_best_val_MAE.pt",
    "PEMS03": PAPER_PROJECT_ROOT
    / "experiments/025-r07_v31_and_l2_conflict_gate/raw_logs/remote_final/cloud-gpu/full_runs"
    / "p02_pems03_v31_3L_lite_7d_s5_pre/2163e2085f07b2f1b9e3203ae4541ba6/R07PretrainForForecasting_best_val_MAE.pt",
    "PEMS04": PAPER_PROJECT_ROOT
    / "experiments/027-r07_v31_pems04_pems07_v1_baseline/raw_logs/remote_final/cloud-gpu/full_runs"
    / "m01_pems04_v31_3L_lite_7d_s1_pre/b16bde105f80e6c5962bfcbfc9f3518e/R07PretrainForForecasting_best_val_MAE.pt",
    "PEMS07": PAPER_PROJECT_ROOT
    / "experiments/027-r07_v31_pems04_pems07_v1_baseline/raw_logs/remote_final/cloud-gpu/full_runs"
    / "m05_pems07_v31_3L_lite_7d_s5_pre/fa5c7ca8c7006246dbc8491d6ed7f523/R07PretrainForForecasting_best_val_MAE.pt",
}
REAL_STAGE2_CKPTS = {
    "PEMS08": PAPER_PROJECT_ROOT
    / "experiments/025-r07_v31_and_l2_conflict_gate/raw_logs/remote_final/cloud-gpu/full_runs"
    / "p06_pems08_v31_3L_s2_k8_l2gate/ba9ba18ed162ac1c2580b9e359d28c6d/R07CachedForecastForForecasting_best_val_MAE.pt",
    "PEMS03": PAPER_PROJECT_ROOT
    / "experiments/025-r07_v31_and_l2_conflict_gate/raw_logs/remote_final/cloud-gpu/full_runs"
    / "p08_pems03_v31_3L_7d_s2_k8_l2gate/3b58e5efc3a9bfffde32cf288f1bec0a/R07CachedForecastForForecasting_best_val_MAE.pt",
    "PEMS04": PAPER_PROJECT_ROOT
    / "experiments/027-r07_v31_pems04_pems07_v1_baseline/raw_logs/remote_final/cloud-gpu/full_runs"
    / "m04_pems04_v31_3L_7d_s2_k8_l2gate/33e4641f883940250dafbb2b75889e13/R07CachedForecastForForecasting_best_val_MAE.pt",
    "PEMS07": PAPER_PROJECT_ROOT
    / "experiments/027-r07_v31_pems04_pems07_v1_baseline/raw_logs/remote_final/cloud-gpu/full_runs"
    / "m08_pems07_v31_3L_7d_s2_k8_l2gate/cd135438b4ef658ddb784abdb4c4021b/R07CachedForecastForForecasting_best_val_MAE.pt",
}


def _make_ring_adj(n: int) -> np.ndarray:
    adj = np.eye(n, dtype=np.float32)
    for i in range(n):
        adj[i, (i + 1) % n] = 0.5
        adj[(i + 1) % n, i] = 0.5
    return adj


class TestFSGPTV1Parity(unittest.TestCase):
    def test_metadata_and_v1_defaults(self):
        self.assertEqual(MODEL_ID, "FSG-PT")
        self.assertEqual(MODEL_VERSION, "v1.0.0")
        self.assertEqual(SOURCE_ARCHIVE_COMMIT, "12d9504")

        pre = FSGPTPretrainConfig()
        self.assertEqual(pre.num_spa_layers, 3)
        self.assertEqual(pre.head_dropout, 0.1)
        self.assertEqual(pre.rep_reg_weight, 0.5)
        self.assertEqual(pre.tail_loss_weight, 2.5)
        self.assertTrue(pre.mask_unsupervised_last_anchor)
        self.assertEqual(pre.used_length, 2016)

        fc = FSGPTCachedForecastConfig()
        self.assertTrue(fc.use_conflict_gate)
        self.assertEqual(fc.conflict_aug_prob, 0.15)

    def test_stage1_bit_exact_parity_with_r07_v31(self):
        for num_spa_layers, used_length in [(3, 2016), (2, 2016), (3, 3240)]:
            with self.subTest(num_spa_layers=num_spa_layers, used_length=used_length):
                torch.manual_seed(123)
                n_nodes = 6
                adj = _make_ring_adj(n_nodes)

                r07_cfg = R07PretrainConfig(
                    arch_name="r7c_v3_spa_framelet",
                    adj_mx=adj,
                    used_length=used_length,
                    use_bf16=False,
                    num_spa_layers=num_spa_layers,
                    use_regime_gate=False,
                    head_dropout=0.1,
                    rep_reg_weight=0.5,
                    tail_loss_weight=2.5,
                    mask_unsupervised_last_anchor=True,
                )
                fsg_cfg = FSGPTPretrainConfig(
                    adj_mx=adj,
                    used_length=used_length,
                    use_bf16=False,
                    num_spa_layers=num_spa_layers,
                    head_dropout=0.1,
                    rep_reg_weight=0.5,
                    tail_loss_weight=2.5,
                    mask_unsupervised_last_anchor=True,
                )
                m_r07 = R07PretrainForForecasting(r07_cfg)
                m_fsg = FSGPTPretrainForForecasting(fsg_cfg)

                self.assertEqual(list(m_r07.state_dict().keys()), list(m_fsg.state_dict().keys()))
                self.assertEqual(
                    sum(p.numel() for p in m_r07.parameters()),
                    sum(p.numel() for p in m_fsg.parameters()),
                )
                m_fsg.load_state_dict(m_r07.state_dict(), strict=True)

                inputs = torch.randn(2, used_length, n_nodes)
                tod = torch.randint(0, 288, (2, used_length, 1)).float() / 288.0
                dow = torch.randint(0, 7, (2, used_length, 1)).float() / 7.0
                ts = torch.cat([tod, dow], dim=-1)

                m_r07.eval()
                m_fsg.eval()
                with torch.no_grad():
                    h_r07, p_r07 = m_r07.encode_last_patch_with_prior(inputs, ts)
                    h_fsg, p_fsg = m_fsg.encode_last_patch_with_prior(inputs, ts)
                    out_r07 = m_r07(inputs, ts)
                    out_fsg = m_fsg(inputs, ts)

                self.assertEqual(float((h_r07 - h_fsg).abs().max().item()), 0.0)
                self.assertEqual(float((p_r07 - p_fsg).abs().max().item()), 0.0)
                self.assertEqual(float((out_r07["prediction"] - out_fsg["prediction"]).abs().max().item()), 0.0)

                m_r07.train()
                m_fsg.train()
                torch.manual_seed(777)
                tr_r07 = m_r07(inputs, ts)
                torch.manual_seed(777)
                tr_fsg = m_fsg(inputs, ts)
                self.assertEqual(float((tr_r07["prediction"] - tr_fsg["prediction"]).abs().max().item()), 0.0)
                self.assertEqual(float((tr_r07["rep_reg_loss"] - tr_fsg["rep_reg_loss"]).abs().max().item()), 0.0)

    def test_stage2_bit_exact_parity_with_r07_legacy_gate(self):
        torch.manual_seed(456)
        n_nodes = 10
        adj = _make_ring_adj(n_nodes)
        supports = [torch.tensor(adj), torch.tensor(adj.T)]

        r07_cfg = R07CachedForecastConfig(
            num_nodes=n_nodes,
            supports=supports,
            use_conflict_gate=True,
            conflict_aug_prob=0.15,
            conflict_gate_mode="legacy",
        )
        fsg_cfg = FSGPTCachedForecastConfig(
            num_nodes=n_nodes,
            supports=supports,
            use_conflict_gate=True,
            conflict_aug_prob=0.15,
        )
        m_r07 = R07CachedForecastForForecasting(r07_cfg)
        m_fsg = FSGPTCachedForecastForForecasting(fsg_cfg)

        self.assertEqual(list(m_r07.state_dict().keys()), list(m_fsg.state_dict().keys()))
        m_fsg.load_state_dict(m_r07.state_dict(), strict=True)

        inputs = torch.randn(4, 12, n_nodes)
        tod = torch.randint(0, 288, (4, 12, 1)).float() / 288.0
        dow = torch.randint(0, 7, (4, 12, 1)).float() / 7.0
        ts = torch.cat([tod, dow], dim=-1)
        cached_h = torch.randn(4, n_nodes, 96)
        periodic = torch.randn(4, 12, n_nodes)
        his_prior = torch.randn(4, 12, n_nodes)
        valid = torch.tensor([True, True, False, True])

        m_r07.eval()
        m_fsg.eval()
        with torch.no_grad():
            y_r07 = m_r07(inputs, ts, cached_h, periodic, his_prior=his_prior, long_inputs_valid=valid)
            y_fsg = m_fsg(inputs, ts, cached_h, periodic, his_prior=his_prior, long_inputs_valid=valid)
        self.assertEqual(float((y_r07 - y_fsg).abs().max().item()), 0.0)

        m_r07.train()
        m_fsg.train()
        torch.manual_seed(999)
        y_r07_tr = m_r07(inputs, ts, cached_h, periodic, his_prior=his_prior, long_inputs_valid=valid)
        torch.manual_seed(999)
        y_fsg_tr = m_fsg(inputs, ts, cached_h, periodic, his_prior=his_prior, long_inputs_valid=valid)
        self.assertEqual(float((y_r07_tr - y_fsg_tr).abs().max().item()), 0.0)

    def test_strict_causality_and_coprime_guard(self):
        torch.manual_seed(42)
        adj = _make_ring_adj(6)
        m = FSGPTPretrainForForecasting(FSGPTPretrainConfig(adj_mx=adj, used_length=288, use_bf16=False))
        m.eval()

        x1 = torch.randn(1, 288, 6)
        x2 = x1.clone()
        x2[:, 144:, :] += 10.0
        ts = torch.zeros(1, 288, 2)
        with torch.no_grad():
            h1 = m.core.encode(_assemble_3ch(x1, ts))
            h2 = m.core.encode(_assemble_3ch(x2, ts))
        self.assertEqual(float((h1[:, :, :12, :] - h2[:, :, :12, :]).abs().max().item()), 0.0)

        for bad_stride in (2, 3, 4, 6, 7, 12, 14):
            with self.assertRaisesRegex(ValueError, "PIT-D2"):
                validate_coprime_stride(bad_stride)
        for good_stride in (1, 5, 11, 13):
            self.assertEqual(validate_coprime_stride(good_stride), good_stride)

    def test_fsgpt_cli_parse_defaults(self):
        examples_dir = str(Path(__file__).resolve().parents[1] / "examples" / "forecasting")
        if examples_dir not in sys.path:
            sys.path.insert(0, examples_dir)
        import fsgpt_pems

        args = fsgpt_pems.parse_args(["--dataset", "PEMS08"])
        self.assertEqual(args.num_spa_layers, 3)
        self.assertTrue(args.use_conflict_gate)
        self.assertEqual(args.conflict_aug_prob, 0.15)
        self.assertEqual(args.train_cache_replicas, 8)
        self.assertTrue(args.mask_unsupervised_last_anchor)
        self.assertEqual(args.lr_schedule, "bs32_step")

    def test_real_v1_checkpoints_load_strict_and_match_r07(self):
        for dataset in ("PEMS08", "PEMS03", "PEMS04", "PEMS07"):
            ckpt_s1 = REAL_STAGE1_CKPTS[dataset]
            ckpt_s2 = REAL_STAGE2_CKPTS[dataset]
            ds_dir = PAPER_PROJECT_ROOT / "datasets" / "basicts_v1" / dataset
            if not (ckpt_s1.is_file() and ckpt_s2.is_file() and ds_dir.is_dir()):
                self.skipTest(f"Local checkpoints/datasets for {dataset} not present")
            with self.subTest(dataset=dataset):
                fsg_s1 = FSGPTPretrainForForecasting(
                    FSGPTPretrainConfig(dataset_name=dataset, dataset_dir=str(ds_dir), use_bf16=False)
                )
                r07_s1 = R07PretrainForForecasting(
                    R07PretrainConfig(
                        arch_name="r7c_v3_spa_framelet",
                        dataset_name=dataset,
                        dataset_dir=str(ds_dir),
                        num_spa_layers=3,
                        use_regime_gate=False,
                        head_dropout=0.1,
                        mask_unsupervised_last_anchor=True,
                        use_bf16=False,
                    )
                )
                info = load_fsgpt_stage1_state_dict(fsg_s1.core, ckpt_s1, allow_cross_city=False)
                self.assertTrue(info["strict"])
                raw_sd = torch.load(str(ckpt_s1), map_location="cpu")
                r07_s1.load_state_dict(raw_sd.get("model_state_dict", raw_sd), strict=True)
                self.assertEqual(
                    sum(p.numel() for p in fsg_s1.parameters()),
                    sum(p.numel() for p in r07_s1.parameters()),
                )

                num_nodes = fsg_s1.core.stem.a_norm.shape[0]
                del fsg_s1, r07_s1, raw_sd
                gc.collect()

                fsg_s2 = FSGPTCachedForecastForForecasting(
                    FSGPTCachedForecastConfig(dataset_name=dataset, dataset_dir=str(ds_dir), num_nodes=num_nodes)
                )
                r07_s2 = R07CachedForecastForForecasting(
                    R07CachedForecastConfig(
                        dataset_name=dataset,
                        dataset_dir=str(ds_dir),
                        num_nodes=num_nodes,
                        use_conflict_gate=True,
                        conflict_aug_prob=0.15,
                        conflict_gate_mode="legacy",
                    )
                )
                sd2 = torch.load(str(ckpt_s2), map_location="cpu")
                sd2_clean = sd2.get("model_state_dict", sd2)
                fsg_s2.load_state_dict(sd2_clean, strict=True)
                r07_s2.load_state_dict(sd2_clean, strict=True)

                fsg_s2.eval()
                r07_s2.eval()
                torch.manual_seed(0)
                inp = torch.randn(1, 12, num_nodes)
                ts = torch.zeros(1, 12, 2)
                h_last = torch.randn(1, num_nodes, 96)
                per = torch.randn(1, 12, num_nodes)
                hp = torch.randn(1, 12, num_nodes)
                with torch.no_grad():
                    y1 = fsg_s2(inp, ts, h_last, per, his_prior=hp)
                    y2 = r07_s2(inp, ts, h_last, per, his_prior=hp)
                self.assertEqual(float((y1 - y2).abs().max().item()), 0.0)
                del fsg_s2, r07_s2, sd2, sd2_clean
                gc.collect()

    def test_real_pems07_to_pems08_zero_shot_cross_city_load(self):
        ckpt_07 = REAL_STAGE1_CKPTS["PEMS07"]
        ds_08 = PAPER_PROJECT_ROOT / "datasets" / "basicts_v1" / "PEMS08"
        if not (ckpt_07.is_file() and ds_08.is_dir()):
            self.skipTest("Local PEMS07 checkpoint or PEMS08 dataset not present")

        m_08 = FSGPTPretrainForForecasting(
            FSGPTPretrainConfig(dataset_name="PEMS08", dataset_dir=str(ds_08), use_bf16=False)
        )
        a_norm_before = m_08.core.stem.a_norm.clone()
        info = load_fsgpt_stage1_state_dict(m_08.core, ckpt_07, allow_cross_city=True)
        self.assertTrue(info["cross_city"])
        self.assertEqual(
            set(info["skipped_buffers"]),
            {"stem.a_norm", "spatial_layers.0.a_norm", "spatial_layers.1.a_norm"},
        )
        self.assertEqual(tuple(m_08.core.stem.a_norm.shape), (170, 170))
        self.assertEqual(float((m_08.core.stem.a_norm - a_norm_before).abs().max().item()), 0.0)

        m_08.eval()
        with torch.no_grad():
            h_last, y_prior = m_08.encode_last_patch_with_prior(
                torch.randn(1, 288, 170),
                torch.zeros(1, 288, 2),
            )
        self.assertEqual(tuple(h_last.shape), (1, 170, 96))
        self.assertEqual(tuple(y_prior.shape), (1, 12, 170))
        self.assertTrue(bool(torch.isfinite(h_last).all()))
        self.assertTrue(bool(torch.isfinite(y_prior).all()))


if __name__ == "__main__":
    unittest.main()
