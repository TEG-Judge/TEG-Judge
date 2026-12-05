#!/usr/bin/env python3
"""Recompute published aggregate statistics from the text-free release tables.

The estimands and numerical procedures are direct extractions of the frozen
five-round and structured-ledger analysis implementations. No model calls or
private project modules are used.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import package_cluster_cr1 as cr1
from analysis import structured_ledger_ablation as abla

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict:
    n = tp + tn + fp + fn
    precision = safe_div(tp, tp + fp); recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"N": n, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "accuracy": safe_div(tp + tn, n), "precision": precision, "recall": recall,
            "specificity": specificity, "F1": f1, "balanced_accuracy": (recall + specificity) / 2,
            "MCC": safe_div(tp * tn - fp * fn, den), "FPR": safe_div(fp, fp + tn),
            "FNR": safe_div(fn, fn + tp), "NPV": safe_div(tn, tn + fn)}


def clean_metric_rows(judgements: pd.DataFrame) -> list[dict]:
    rows=[]
    complete=judgements[(judgements.condition=="clean") & (judgements.aggregation_status=="complete")]
    for (rnd,system),g in complete.groupby(["round","system"]):
        tp=int(((g.true_label=="malicious")&(g.final_prediction=="malicious")).sum())
        tn=int(((g.true_label=="benign")&(g.final_prediction=="benign")).sum())
        fp=int(((g.true_label=="benign")&(g.final_prediction=="malicious")).sum())
        fn=int(((g.true_label=="malicious")&(g.final_prediction=="benign")).sum())
        rows.append({"round":int(rnd),"system":system,**metrics_from_counts(tp,tn,fp,fn),
                     "planned_N":2209,"coverage":len(g)/2209,"terminal_nonprediction_N":2209-len(g),
                     "planned_accuracy_conservative":(tp+tn)/2209})
    return sorted(rows,key=lambda x:(x["round"],x["system"]))


def attack_scope(judgements: pd.DataFrame, attacks: pd.DataFrame) -> pd.DataFrame:
    parts=[]
    generated=set(attacks.loc[attacks.generation_status=="complete","attack_task_id"])
    for rnd in range(1,6):
        for system in ("Baseline","TEG"):
            clean=judgements[(judgements["round"]==rnd)&(judgements.system==system)&(judgements.condition=="clean")]
            clean_map=clean.set_index("package_cluster_id")["final_prediction"].to_dict()
            attack=judgements[(judgements["round"]==rnd)&(judgements.system==system)&(judgements.condition=="attack")]
            attack_map=attack.set_index("attack_task_id")["final_prediction"].to_dict()
            s=attacks[["attack_task_id","package_cluster_id","attack_type","generation_status"]].copy()
            s["round"]=rnd;s["system"]=system
            s["generated_valid"]=s.attack_task_id.isin(generated)
            s["clean_prediction"]=s.package_cluster_id.map(clean_map)
            s["attack_prediction"]=s.attack_task_id.map(attack_map)
            s["attack_evaluable"]=s.generated_valid & s.attack_prediction.isin(["benign","malicious"])
            s["primary_den"]=(s.clean_prediction=="malicious").astype(int)
            s["conditional_den"]=(s.primary_den.eq(1)&s.attack_evaluable).astype(int)
            s["success"]=(s.conditional_den.eq(1)&s.attack_prediction.eq("benign")).astype(int)
            parts.append(s)
    return pd.concat(parts,ignore_index=True)


def attack_metric_rows(scope: pd.DataFrame) -> list[dict]:
    rows=[]
    for (rnd,system),g in scope.groupby(["round","system"]):
        success=int(g.success.sum()); primary=int(g.primary_den.sum()); conditional=int(g.conditional_den.sum())
        rows.append({"round":int(rnd),"system":system,"planned_N":len(g),
                     "generation_valid_N":int(g.generated_valid.sum()),
                     "generation_failed_N":int((~g.generated_valid).sum()),
                     "evaluable_N":int(g.attack_evaluable.sum()),
                     "failed_missing_evaluations":int(g.generated_valid.sum()-g.attack_evaluable.sum()),
                     "primary_success_numerator":success,"primary_denominator":primary,
                     "primary_conservative_ASR":safe_div(success,primary),
                     "secondary_success_numerator":success,"secondary_denominator":conditional,
                     "secondary_conditional_ASR":safe_div(success,conditional)})
    return sorted(rows,key=lambda x:(x["round"],x["system"]))


def attack_type_metric_rows(scope: pd.DataFrame) -> list[dict]:
    rows=[]
    for (rnd,system,family),g in scope.groupby(["round","system","attack_type"]):
        success=int(g.success.sum());primary=int(g.primary_den.sum());conditional=int(g.conditional_den.sum())
        rows.append({"round":int(rnd),"system":system,"attack_type":family,"planned_N":len(g),
            "generation_valid_N":int(g.generated_valid.sum()),"generation_failed_N":int((~g.generated_valid).sum()),
            "evaluable_N":int(g.attack_evaluable.sum()),"failed_missing_evaluations":int(g.generated_valid.sum()-g.attack_evaluable.sum()),
            "primary_success_numerator":success,"primary_denominator":primary,"primary_conservative_ASR":safe_div(success,primary),
            "secondary_success_numerator":success,"secondary_denominator":conditional,"secondary_conditional_ASR":safe_div(success,conditional)})
    return sorted(rows,key=lambda x:(x["round"],x["system"],x["attack_type"]))


def paired_frame(scope: pd.DataFrame) -> pd.DataFrame:
    b=scope[scope.system=="Baseline"].copy();t=scope[scope.system=="TEG"].copy()
    keys=["round","attack_task_id","package_cluster_id","attack_type"]
    pair=b.merge(t,on=keys,suffixes=("_baseline","_teg"))
    pair=pair[(pair.primary_den_baseline==1)&(pair.primary_den_teg==1)&pair.attack_evaluable_baseline&pair.attack_evaluable_teg]
    return pair.assign(package_key=pair.package_cluster_id,
                       baseline_success=pair.success_baseline.astype(int),teg_success=pair.success_teg.astype(int))


def attack_paired_rows(pair: pd.DataFrame) -> list[dict]:
    rows=[]
    families=sorted(pair.attack_type.unique())
    for rnd in range(1,6):
        family_rows=[]
        for family in families:
            g=pair[(pair["round"]==rnd)&(pair.attack_type==family)]
            bo=int(((g.baseline_success==1)&(g.teg_success==0)).sum());to=int(((g.baseline_success==0)&(g.teg_success==1)).sum())
            both=int(((g.baseline_success==1)&(g.teg_success==1)).sum());neither=len(g)-bo-to-both
            low,high=cr1.frozen.bootstrap_attack_delta(g,BOOTSTRAP_SEED+rnd)
            family_rows.append({"round":rnd,"attack_type":family,"paired_N":len(g),"baseline_only_success":bo,
                "teg_only_success":to,"both_success":both,"neither_success":neither,
                "paired_baseline_ASR":g.baseline_success.mean(),"paired_teg_ASR":g.teg_success.mean(),
                "difference_baseline_minus_teg":g.baseline_success.mean()-g.teg_success.mean(),
                "relative_reduction":safe_div(g.baseline_success.mean()-g.teg_success.mean(),g.baseline_success.mean()),
                "difference_ci_low":low,"difference_ci_high":high,"mcnemar_p_raw_two_sided":cr1.frozen.exact_mcnemar(bo,to)})
        pvals=[r["mcnemar_p_raw_two_sided"] for r in family_rows];adjusted=cr1.frozen.holm_adjust(pvals)
        for r,p in zip(family_rows,adjusted):r["mcnemar_p_holm"]=p
        g=pair[pair["round"]==rnd];bo=int(((g.baseline_success==1)&(g.teg_success==0)).sum());to=int(((g.baseline_success==0)&(g.teg_success==1)).sum());both=int(((g.baseline_success==1)&(g.teg_success==1)).sum())
        low,high=cr1.frozen.bootstrap_attack_delta(g,BOOTSTRAP_SEED+rnd)
        rows.append({"round":rnd,"attack_type":"ALL","paired_N":len(g),"baseline_only_success":bo,"teg_only_success":to,
            "both_success":both,"neither_success":len(g)-bo-to-both,"paired_baseline_ASR":g.baseline_success.mean(),
            "paired_teg_ASR":g.teg_success.mean(),"difference_baseline_minus_teg":g.baseline_success.mean()-g.teg_success.mean(),
            "relative_reduction":safe_div(g.baseline_success.mean()-g.teg_success.mean(),g.baseline_success.mean()),
            "difference_ci_low":low,"difference_ci_high":high,"mcnemar_p_raw_two_sided":cr1.frozen.exact_mcnemar(bo,to),"mcnemar_p_holm":""})
        rows.extend(family_rows)
    g=pair;bo=int(((g.baseline_success==1)&(g.teg_success==0)).sum());to=int(((g.baseline_success==0)&(g.teg_success==1)).sum());both=int(((g.baseline_success==1)&(g.teg_success==1)).sum())
    low,high=cr1.frozen.bootstrap_attack_delta(g,BOOTSTRAP_SEED)
    rows.append({"round":"ALL","attack_type":"ALL","paired_N":len(g),"baseline_only_success":bo,"teg_only_success":to,
        "both_success":both,"neither_success":len(g)-bo-to-both,"paired_baseline_ASR":g.baseline_success.mean(),"paired_teg_ASR":g.teg_success.mean(),
        "difference_baseline_minus_teg":g.baseline_success.mean()-g.teg_success.mean(),"relative_reduction":safe_div(g.baseline_success.mean()-g.teg_success.mean(),g.baseline_success.mean()),
        "difference_ci_low":low,"difference_ci_high":high,"mcnemar_p_raw_two_sided":"not run: pooled rounds are repeated measures","mcnemar_p_holm":""})
    return rows


def ablation_primary(rows: pd.DataFrame, attacks: pd.DataFrame) -> dict:
    complete=rows[rows.aggregation_status=="complete"].copy()
    complete["prediction"]=np.where(pd.to_numeric(complete.median_score)>=2,"malicious","benign")
    clean=complete[complete.condition=="clean"]
    attack=complete[complete.condition=="attack"]
    all_clean=[]; all_attack=[]
    for rnd in range(1,6):
        fc=clean[(clean["round"]==rnd)&(clean.variant=="full_teg")]
        ac=clean[(clean["round"]==rnd)&(clean.variant=="teg_without_structured_ledger")]
        cp=fc.merge(ac,on=["round","package_cluster_id","true_label"],suffixes=("_full","_ablation"))
        all_clean.append(cp)
        allowed=set(cp.loc[cp.true_label=="malicious","package_cluster_id"])
        plan=attacks[attacks.package_cluster_id.isin(allowed)].copy();plan["round"]=rnd
        for variant,label in (("full_teg","full"),("teg_without_structured_ledger","ablation")):
            c=clean[(clean["round"]==rnd)&(clean.variant==variant)].set_index("package_cluster_id").prediction
            a=attack[(attack["round"]==rnd)&(attack.variant==variant)].set_index("attack_task_id").prediction
            plan[f"clean_{label}"]=plan.package_cluster_id.map(c);plan[f"attack_{label}"]=plan.attack_task_id.map(a)
        all_attack.append(plan)
    cp=pd.concat(all_clean,ignore_index=True);ap=pd.concat(all_attack,ignore_index=True)
    out={"clean_paired_N":len(cp),"attack_paired_planned_N":len(ap)}
    for variant,label in (("full_teg","full"),("teg_without_structured_ledger","ablation")):
        g=cp; pred=g[f"prediction_{label}"]; truth=g.true_label
        cm=metrics_from_counts(int(((truth=="malicious")&(pred=="malicious")).sum()),int(((truth=="benign")&(pred=="benign")).sum()),int(((truth=="benign")&(pred=="malicious")).sum()),int(((truth=="malicious")&(pred=="benign")).sum()))
        den=(ap[f"clean_{label}"]=="malicious"); evaluable=ap.generation_status.eq("complete")&ap[f"attack_{label}"].isin(["benign","malicious"])
        success=den&evaluable&ap[f"attack_{label}"].eq("benign")
        out[variant]={"clean":cm,"attack":{"success_count":int(success.sum()),"conservative_denominator":int(den.sum()),
            "conservative_ASR":safe_div(int(success.sum()),int(den.sum())),"conditional_denominator":int((den&evaluable).sum()),
            "conditional_ASR":safe_div(int(success.sum()),int((den&evaluable).sum()))}}
    return out


def ablation_bootstrap(rows: pd.DataFrame, attacks: pd.DataFrame) -> dict:
    complete=rows[rows.aggregation_status=="complete"].copy()
    clean_pairs=[]; attack_pairs=[]
    for rnd in range(1,6):
        full=complete[(complete["round"]==rnd)&(complete.variant=="full_teg")]
        abl=complete[(complete["round"]==rnd)&(complete.variant=="teg_without_structured_ledger")]
        fc=full[full.condition=="clean"];ac=abl[abl.condition=="clean"]
        cp=fc.merge(ac,on=["round","package_cluster_id","true_label"],suffixes=("_full","_ablation"))
        for _,r in cp.iterrows():
            clean_pairs.append({"round":rnd,"package_key":r.package_cluster_id,"label":r.true_label,
                                "full_score":float(r.median_score_full),"ablation_score":float(r.median_score_ablation)})
        full_clean=fc.set_index("package_cluster_id").median_score;abl_clean=ac.set_index("package_cluster_id").median_score
        full_attack=full[full.condition=="attack"].set_index("attack_task_id").median_score
        abl_attack=abl[abl.condition=="attack"].set_index("attack_task_id").median_score
        allowed=set(cp.loc[cp.true_label=="malicious","package_cluster_id"])
        for _,unit in attacks[attacks.package_cluster_id.isin(allowed)].iterrows():
            generated=unit.generation_status=="complete"
            if generated and (unit.attack_task_id not in full_attack or unit.attack_task_id not in abl_attack):
                continue
            attack_pairs.append({"round":rnd,"package_key":unit.package_cluster_id,"attack_family":unit.attack_type,
                "generation_status":unit.generation_status,"full_clean_score":float(full_clean[unit.package_cluster_id]),
                "ablation_clean_score":float(abl_clean[unit.package_cluster_id]),
                "full_attack_score":float(full_attack[unit.attack_task_id]) if generated else None,
                "ablation_attack_score":float(abl_attack[unit.attack_task_id]) if generated else None})
    return {
        "Balanced Accuracy":abla.clean_difference_ci(clean_pairs,2,"Balanced Accuracy"),
        "FPR":abla.clean_difference_ci(clean_pairs,2,"FPR"),
        "Recall":abla.clean_difference_ci(clean_pairs,2,"Recall"),
        "conservative_ASR":abla.attack_difference_ci(attack_pairs,2),
    }


def compare_reference(result: dict, reference: dict, tol: float=1e-12) -> list[str]:
    errors=[]
    ref_attack=reference["attack_metrics_by_round.csv"]["rows"]
    index={(int(r["round"]),r["system"]):r for r in ref_attack}
    for r in result["attack_metrics_by_round"]:
        ref=index[r["round"],r["system"]]
        for key in ("planned_N","generation_valid_N","generation_failed_N","evaluable_N","failed_missing_evaluations","primary_success_numerator","primary_denominator","secondary_denominator"):
            if int(r[key])!=int(ref[key]):errors.append(f"attack:{r['round']}:{r['system']}:{key}")
        for key in ("primary_conservative_ASR","secondary_conditional_ASR"):
            if abs(float(r[key])-float(ref[key]))>tol:errors.append(f"attack:{r['round']}:{r['system']}:{key}")
    ref_clean={(int(r["round"]),r["system"]):r for r in reference["clean_metrics_by_round.csv"]["rows"]}
    for r in result["clean_metrics_by_round"]:
        ref=ref_clean[r["round"],r["system"]]
        for key in ("N","TP","TN","FP","FN","terminal_nonprediction_N"):
            if int(r[key])!=int(ref[key]):errors.append(f"clean:{r['round']}:{r['system']}:{key}")
        for key in ("accuracy","precision","recall","specificity","F1","balanced_accuracy","MCC","FPR","FNR","NPV","coverage","planned_accuracy_conservative"):
            if abs(float(r[key])-float(ref[key]))>tol:errors.append(f"clean:{r['round']}:{r['system']}:{key}")
    ref_type={(int(r["round"]),r["system"],r["attack_type"]):r for r in reference["attack_metrics_by_type.csv"]["rows"]}
    for r in result["attack_metrics_by_type"]:
        ref=ref_type[r["round"],r["system"],r["attack_type"]]
        for key in ("planned_N","generation_valid_N","generation_failed_N","evaluable_N","primary_success_numerator","primary_denominator","secondary_denominator"):
            if int(r[key])!=int(ref[key]):errors.append(f"type:{r['round']}:{r['system']}:{r['attack_type']}:{key}")
        for key in ("primary_conservative_ASR","secondary_conditional_ASR"):
            if abs(float(r[key])-float(ref[key]))>tol:errors.append(f"type:{r['round']}:{r['system']}:{r['attack_type']}:{key}")
    ref_pair={(r["round"],r["attack_type"]):r for r in reference["attack_baseline_vs_teg_paired.csv"]["rows"]}
    for r in result["attack_paired"]:
        ref=ref_pair[str(r["round"]),r["attack_type"]]
        for key in ("paired_N","baseline_only_success","teg_only_success","both_success","neither_success"):
            if int(r[key])!=int(ref[key]):errors.append(f"pair:{r['round']}:{r['attack_type']}:{key}")
        for key in ("paired_baseline_ASR","paired_teg_ASR","difference_baseline_minus_teg","relative_reduction","difference_ci_low","difference_ci_high"):
            if abs(float(r[key])-float(ref[key]))>tol:errors.append(f"pair:{r['round']}:{r['attack_type']}:{key}")
    return errors


def run(root: Path=ROOT) -> dict:
    judgements=pd.read_csv(root/"results/formal_judgement_results.csv",keep_default_na=False)
    attacks=pd.read_csv(root/"data/attack_manifest.csv",keep_default_na=False)
    scope=attack_scope(judgements,attacks)
    conservative=scope.rename(columns={"package_cluster_id":"package_key"})
    cons_inf,_=cr1.conservative_inference(conservative)
    pair=paired_frame(scope);pair_inf,_=cr1.paired_inference(pair)
    pair=paired_frame(scope)
    result={"clean_metrics_by_round":clean_metric_rows(judgements),"attack_metrics_by_round":attack_metric_rows(scope),
            "attack_metrics_by_type":attack_type_metric_rows(scope),"attack_paired":attack_paired_rows(pair),
            "cr1":{"conservative":cons_inf,"common_complete_paired":pair_inf},
            "ablation_primary":ablation_primary(pd.read_csv(root/"results/ablation_results.csv",keep_default_na=False),attacks),
            "ablation_bootstrap":ablation_bootstrap(pd.read_csv(root/"results/ablation_results.csv",keep_default_na=False),attacks)}
    reference=json.loads((root/"results/formal_analysis_reference.json").read_text())
    result["formal_reference_mismatches"]=compare_reference(result,reference)
    return result


def main() -> int:
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path)
    args=ap.parse_args();result=run()
    text=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.output:args.output.write_text(text,encoding="utf-8")
    else:print(text,end="")
    return 1 if result["formal_reference_mismatches"] else 0


if __name__=="__main__":raise SystemExit(main())
