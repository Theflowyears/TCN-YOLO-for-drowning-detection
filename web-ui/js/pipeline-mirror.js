// 契约镜像（演示用）：与 src/drone_rescue/{alerts.py, pipeline.py} 的契约保持一致。
// 权威实现是 Python 侧；本文件仅用于前端视觉调试，不得视为生产实现。
"use strict";

const PIPELINE_MIRROR = {
  logit(p) {
    p = Math.min(1 - 1e-7, Math.max(1e-7, p));
    return Math.log(p / (1 - p));
  },
  sigmoid(z) { return 1 / (1 + Math.exp(-z)); },

  // Task 14 + §6.2.1：log-odds 融合 w·tcn + (1-w)·检测。
  // 缺时序证据时**不打分**（fusion / tcn_only），该帧不进告警积分器；
  // 仅 yolo_only 演示 legacy_3class 的检测支兜底（候选集已由溺水类门控）。
  fuse({ mode, w, yoloConf, tcnProb }) {
    const yl = this.logit(yoloConf);
    if (mode === "yolo_only") return { score: this.sigmoid(yl), evidence: "detector-only" };
    if (mode === "tcn_only") {
      if (tcnProb == null) return { score: 0, evidence: "none" };
      return { score: this.sigmoid(this.logit(tcnProb)), evidence: "temporal" };
    }
    // yolo_tcn_fusion：person_agnostic 契约——没有时序证据就不打分。
    if (tcnProb == null) return { score: 0, evidence: "none" };
    return {
      score: this.sigmoid(w * this.logit(tcnProb) + (1 - w) * yl),
      evidence: "temporal+detector",
    };
  },

  // I2 裁定契约（qoder 步骤20；权威实现 alerts.py，Task 12 已落地）：
  //   risk >= threshold    credit = min(credit + 1, min_credit)   ← 上限即 min_credit
  //   risk <  reset_below  credit = 0                             ← 事件明确结束，硬清零
  //   死区（两者之间）      credit = max(credit - decay_per_frame, 0)
  //   credit >= min_credit 且过冷却 → 发射，credit 归 0 重新累计
  // 积分量程恒为 [0, min_credit]；credit == min_credit 且未发射 = 「已达上限·待冷却」。
  //
  // legacy 契约（现 shipped 后端 drone-rescue-detection 的真实行为，供对照）：
  //   命中 uncapped consecutive += 1（v0 实测 78 分之因），未命中按帧衰减不归零，
  //   发射后不清积分。选择哪个契约，页面上的积分条就是谁的量程。
  makeCreditMachine({ alertThreshold, minCredit, decayPerFrame, minLength,
                      cooldownFrames, resetBelow, contract }) {
    return {
      credit: 0, lastEmitFrame: -Infinity, emits: 0, lastEmitCredit: 0,
      pending: false, // credit 已达 min_credit 但在冷却期内 = 待发状态（量程顶部的独立态）
      capped: contract !== "legacy",
      update(frameIndex, trackFrameCount, score) {
        if (this.capped) {
          if (score >= alertThreshold) this.credit = Math.min(this.credit + 1, minCredit);
          else if (score < resetBelow) this.credit = 0;
          else this.credit = Math.max(0, this.credit - decayPerFrame);
        } else {
          // legacy：无上限、无硬清零（现 shipped 后端行为，量程外增长属实但条无意义——I2 教训）
          if (score >= alertThreshold) this.credit += 1;
          else this.credit = Math.max(0, this.credit - decayPerFrame);
        }
        const canEmit = this.credit >= minCredit && trackFrameCount >= minLength;
        const cooled = frameIndex - this.lastEmitFrame >= cooldownFrames;
        this.pending = canEmit && !cooled;
        if (canEmit && cooled) {
          this.lastEmitFrame = frameIndex; this.emits += 1;
          this.lastEmitCredit = this.credit; // 发射瞬间的积分（归零前），供事件行诚实显示
          if (this.capped) this.credit = 0; // 裁定契约：发射后归零重新累计；legacy 不清
          this.pending = false;
          return true;
        }
        return false;
      },
    };
  },
};
