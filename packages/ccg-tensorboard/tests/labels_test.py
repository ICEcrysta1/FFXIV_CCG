from ccg_tensorboard.labels import tensorboard_tag


def test_bc_accuracy_tags_distinguish_skill_categories_and_mtp_depths():
    assert tensorboard_tag("validation/gcd_top1_accuracy") == "验证/GCD Top-1准确率"
    assert tensorboard_tag("train/epoch/ogcd_top1_accuracy") == "训练/每轮/oGCD Top-1准确率"
    assert tensorboard_tag("train/step/mtp_1_top1_accuracy") == "训练/记录区间/MTP第1级Top-1准确率"
    assert tensorboard_tag("train/epoch/mtp_12_top3_accuracy") == "训练/每轮/MTP第12级Top-3准确率"
    assert tensorboard_tag("mtp_12_custom_metric") == "mtp_12_custom_metric"


def test_unknown_fields_and_action_ids_are_preserved_without_fixed_layer_limit():
    assert tensorboard_tag("gradients/encoder.layers.37.gate_proj.bias") == (
        "梯度/编码器第38层/前馈门控投影/偏置（encoder.layers.37.gate_proj.bias）"
    )
    assert tensorboard_tag("parameters/input_encoder.scene_proj.7.weight") == (
        "参数/输入编码器/场景投影/第8项/权重（input_encoder.scene_proj.7.weight）"
    )
    assert tensorboard_tag("parameters/custom_module.weight") == "参数/custom_module/权重（custom_module.weight）"
    assert tensorboard_tag("validation/actions/loss/recall") == "验证/动作/loss/召回率"
    assert tensorboard_tag("validation/actions/loss") == "验证/动作/loss/精确率与召回率曲线"
    assert tensorboard_tag("train/step/custom_metric") == "训练/记录区间/custom_metric"
    assert tensorboard_tag("diagnostics/nonfinite_samples/gradients/encoder.layers.37.gate_proj.bias") == (
        "诊断/非有限值采样数/梯度/编码器第38层/前馈门控投影/偏置（encoder.layers.37.gate_proj.bias）"
    )
