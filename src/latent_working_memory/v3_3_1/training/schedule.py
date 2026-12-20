"""训练日程。step 从 0 开始，表示本次更新之前已完成的步数。"""


def stage0_phase(training, step):
    warmup = training.objective.warmup_steps(training.loop.total_steps)
    return 1 if step < warmup else 2


def context_cap(config, step):
    training = config.training
    if config.stage == "stage0":
        objective = training.objective
        if stage0_phase(training, step) == 1:
            return objective.phase1_max_tokens
        return objective.phase2_max_tokens
    if config.stage == "stage_a":
        levels = training.data.length_curriculum
        index = step * len(levels) // training.loop.total_steps
        return levels[min(len(levels) - 1, index)]
    return training.data.max_context_tokens


def validation_caps(config, completed_steps):
    """Stage 0 沿用刚完成的阶段，Stage A 验证不随课程推进，始终用最后一档。"""
    if config.stage == "stage0":
        return None, context_cap(config, max(0, completed_steps - 1))
    data = config.training.data
    qa_cap = data.length_curriculum[-1] if config.stage == "stage_a" else data.max_context_tokens
    return qa_cap, min(qa_cap, 8192)


def stage_b_schedule(config, step):
    """B2 的样本配额与自选概率分别使用，max_self_prob 为零时仍可进入 B2。"""
    if config.stage not in {"stage_b", "stage_b_explicit"}:
        return False, None
    training = config.training
    progress = (step + 1) / training.loop.total_steps
    objective = training.objective
    fraction = (progress - objective.b1_ratio) / (1 - objective.b1_ratio)
    return progress > objective.b1_ratio, objective.max_self_prob * min(1.0, max(0.0, fraction))


def gate_temperature(training, step):
    objective = training.objective
    progress = step / max(training.loop.total_steps - 1, 1)
    return (1 - progress) * objective.gate_temperature + progress * objective.gate_temp_end
