# FKC-021 reproduction and handoff

Use the repository root with Python and NumPy. Independent verification reconstructs the pilot, training pool sampling, all primitive traces, native labels, learned gates, exact closures, and cost readout.

```text
python -m fkc021.verify
```

For a fresh run in an unused scratch directory:

```text
python -m fkc021.run train scratch-fkc021
python -m fkc021.run probes scratch-fkc021
python -m fkc021.run controls scratch-fkc021
python -m fkc021.standalone scratch-fkc021
```

From within the scratch directory:

```text
python -m zipfile -c run.zip learner.json probes.json controls.json standalone.json
```

From the repository root:

```text
python -m fkc021.verify --archive scratch-fkc021/run.zip --out scratch-fkc021/summary.json
```

Native training loads authenticated native ancestors and records its own paired construction outcomes. Reserved probes are excluded from candidate generation and never change a training decision. Direct closure is measured after the learner outputs are frozen. The standalone run checks identical upper proofs, choices and witnesses while measuring single-action deployment separately. Timing may vary between runs. All scientific outputs outside timings and environment metadata should reproduce.

Preserve the distinction between the benefit of fixed deferral and the lack of a transfer advantage from the learned selector. The observed knowledge-conditioned experience choices did create different discovery opportunities. The upper-gap policy produced more useful comparative evidence under this design, and the limited oracle headroom leaves a weak case for more gate optimization in this particular setting. The open developmental question is whether acquired knowledge can lead to genuinely new investigative or constructive procedures under opportunities where exact closure is a meaningful but less dominant control. Preserve the fixed schedules, exact controls, and the earlier loose-bound cases when testing that question.
