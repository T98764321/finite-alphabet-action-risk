from pathlib import Path

src = Path("audit_zero_path_factorial.py")
dst = Path("audit_zero_path_factorial_layers.py")

s = src.read_text()

replacements = [
    (
        'OUT = Path("zero_path_factorial_audit")',
        'OUT = Path("zero_path_factorial_layer_audit")',
    ),
    (
        '''                            key = (
                                n, scenario, arm, selected_anchor,
                                stage, s
                            )''',
        '''                            key = (
                                n, seed, scenario, arm, lam,
                                selected_anchor, stage, s
                            )''',
    ),
    (
        '''        n, scenario, arm, selected, stage, source = key
        count = value["symbols"]
        rows.append({
            "N": n,
            "scenario": scenario,
            "arm": arm,
            "selected_anchor": selected,
            "decoder_stage": stage,
            "source_symbol": source,
            "symbols": count,
            "distortion_rate": value["errors"]/count,
            "p_L_rate": value["lyapunov_events"]/count,
        })''',
        '''        n, seed, scenario, arm, lam, selected, stage, source = key
        count = value["symbols"]
        rows.append({
            "N": n,
            "seed": seed,
            "scenario": scenario,
            "arm": arm,
            "lambda": lam,
            "selected_anchor": selected,
            "decoder_stage": stage,
            "source_symbol": source,
            "symbols": count,
            "errors": value["errors"],
            "lyapunov_events": value["lyapunov_events"],
            "distortion_rate": value["errors"]/count,
            "p_L_rate": value["lyapunov_events"]/count,
        })''',
    ),
]

for old, new in replacements:
    count = s.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, got {count}:\n{old}"
        )
    s = s.replace(old, new)

dst.write_text(s)
print(f"Created {dst}")
print("Original experiment script unchanged.")
