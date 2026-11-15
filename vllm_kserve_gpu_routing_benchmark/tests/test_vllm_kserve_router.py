import json
import unittest
from pathlib import Path

from vllm_kserve_gpu_routing_benchmark.vllm_kserve_router import (
    SublinearCentroidLinearRouter,
    compute_gpu_serving_profile,
)


class TestVllmKServeRouter(unittest.TestCase):
    def test_gpu_serving_profile_awq_compression(self) -> None:
        prof = compute_gpu_serving_profile()
        self.assertGreater(prof["vram_compression_ratio"], 3.0)
        self.assertTrue(prof["single_24gb_gpu_fit"])

    def test_linear_router_classification_and_confidence(self) -> None:
        samples = [
            ("my card payment was declined at checkout", "declined_card_payment"),
            ("why was my debit card payment declined", "declined_card_payment"),
            ("i need to reset my mobile app passcode", "passcode_forgotten"),
            ("forgot my login pin passcode for the app", "passcode_forgotten"),
        ]
        router = SublinearCentroidLinearRouter()
        router.fit(samples, epochs=6, lr=0.4)
        pred, top3, conf = router.predict_with_confidence("card payment declined today")
        self.assertEqual(pred, "declined_card_payment")
        self.assertIn("declined_card_payment", top3)
        self.assertGreater(conf, 0.50)

    def test_kserve_manifest_and_metrics_artifact(self) -> None:
        mod_dir = Path(__file__).resolve().parents[1]
        kserve_yaml = (mod_dir / "k8s" / "kserve_vllm_qwen_inferenceservice.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("InferenceService", kserve_yaml)
        self.assertIn("--quantization=awq", kserve_yaml)
        self.assertIn("nvidia.com/gpu", kserve_yaml)

        metrics_file = mod_dir / "outputs" / "vllm_kserve_routing_metrics.json"
        if metrics_file.exists():
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            self.assertEqual(data["holdout_test_utterances"], 3080)
            self.assertGreater(
                data["cascade_vllm_kserve_metrics"]["cascade_accuracy"],
                data["classifier_only_metrics"]["top1_accuracy"],
            )


if __name__ == "__main__":
    unittest.main()
