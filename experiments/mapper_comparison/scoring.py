"""Executed PER-713 audit-eligible comparator endpoints, without private audit data."""
import collections
from types import SimpleNamespace
from mapping import probe_labels as pl
from experiments.reports import scoring as st

def done(value):
    return value is True or isinstance(value, dict) and (value.get("v") == "y" or value.get("done") is True)

audit = SimpleNamespace(done=done)
def rate(a,b):return a/b if b else None

def prf(tp,fp,fn):
 return {'tp':tp,'fp':fp,'fn':fn,'precision':rate(tp,tp+fp),'recall':rate(tp,tp+fn),'f1':rate(2*tp,2*tp+fp+fn)}

def scores(cs):
 total=[sum(x[i]for x in cs.values())for i in range(3)]; eligible=[v for v in cs.values() if v[0]+v[2]]
 out={'micro':prf(*total),'macro_gold_positive_lesions':len(eligible)}
 for k in ['precision','recall','f1']:
  vs=[prf(*v)[k] or 0.0 for v in eligible];out['macro_'+k]=rate(sum(vs),len(vs))
 return out

def reviewed_report_metrics(ids,verdicts,reports,pred):
 counts=collections.Counter(); thread_counts=collections.Counter(); cs=collections.defaultdict(lambda:[0,0,0]); sample=[]; eligibility=collections.Counter(); ntp=nden=0; nreports=0;conflicting_n=0
 for rid in ids:
  rr=verdicts[rid];report=reports[rid]; reasons=set()
  if not audit.done(rr.get('report')):reasons.add('report_not_done')
  expected=[x['id']for x in report['stmts']]or['#report']
  if any(not audit.done(rr.get('mapped_statements',{}).get(sid))for sid in expected):reasons.add('statement_review_not_done')
  truth=set()
  for thread in report['threads']:
   if thread['kind']!='finding':continue
   f=rr.get('f',{}).get(thread['k'],{});sh=f.get('shown',{});final=thread['final']
   if f.get('lesion')!='exact' or f.get('presence')!='exact':reasons.add('unresolved_identity_or_presence')
   elif sh.get('presence')not in('present','absent'):reasons.add('nonbinary_presence')
   elif sh.get('presence')=='present':truth.add(sh['lesion'])
   if sh.get('lesion')!=final.get('lesion')or sh.get('presence')!=final.get('presence'):reasons.add('shown_final_mismatch')
  for stmt in rr.get('mapped_statements',{}).values():
   if stmt.get('missed_items'):reasons.add('miss_without_resolved_lesion_polarity')
  # Recovery is measured on shared immutable statement IDs, without asserting correctness of new model findings.
  def signature(lesion,presence,attrs,sids):return (lesion,presence,tuple(sorted(attrs)),tuple(sorted(sids)))
  predicted_threads=collections.Counter(signature(f['lesion'],f['presence'],[(v['attribute'],v['value'])for v in f.get('values',[])if not v.get('assumed')],f.get('statement_ids',[]))for f in pred[rid]['findings']if f.get('from')not in pl.CODE)
  verified_thread_signatures=collections.Counter()
  for t in report['threads']:
   if t['kind']!='finding':continue
   f=rr.get('f',{}).get(t['k'],{});shown=f.get('shown',{});complete=f.get('lesion')=='exact'and f.get('presence')=='exact'
   complete &= all(f.get('attrs',{}).get(attr[0],{}).get('a')=='exact'and f.get('attrs',{}).get(attr[0],{}).get('val')=='exact'for attr in shown.get('attrs',[]))
   if shown.get('share')and shown.get('presence')=='present':complete &= f.get('share')=='exact'
   if f.get('share')is not None:complete &= f['share']=='exact'
   if complete:
    sig=signature(shown['lesion'],shown['presence'],[(x[0],x[1])for x in shown.get('attrs',[])if len(x)<3 or not x[2]],t.get('sids',[]));verified_thread_signatures[sig]+=1;thread_counts['eligible_verified_exact_threads']+=1
    if predicted_threads[sig]>0:thread_counts['recovered_threads']+=1;predicted_threads[sig]-=1
  thread_counts['duplicate_verified_signature_excess_threads']+=sum(n-1 for n in verified_thread_signatures.values()if n>1)
  thread_counts['reports_with_duplicate_verified_signatures']+=any(n>1 for n in verified_thread_signatures.values())
  # Absence/presence in distinct groups is clinically compatible; same-group contradictions are excluded.
  cells=collections.defaultdict(set)
  for t in report['threads']:
   if t['kind']=='finding':cells[(t['final']['lesion'],t['final'].get('group'))].add(t['final']['presence'])
  if any('present'in v and'absent'in v for v in cells.values()):reasons.add('same_group_polarity_conflict')
  if reasons:eligibility.update(reasons)
  else:
   predicted={f['lesion']for f in pred[rid]['findings']if f['presence']=='present'and f.get('from')not in pl.CODE}
   sample.append(0.0 if pred[rid].get('_failed')else st.sample_f1(truth,predicted));counts['eligible_reports']+=1;counts['reference_positive_lesion_calls']+=len(truth);counts['predicted_positive_lesion_calls']+=len(predicted);counts['reference_clean_reports']+=not truth;counts['clean_reports_with_FP']+=not truth and bool(predicted);counts['failed_output_reports']+=bool(pred[rid].get('_failed'));counts['failed_output_reference_clean_reports']+=bool(pred[rid].get('_failed'))and not truth
   for les in truth|predicted:
    cs[les][0]+=les in truth and les in predicted;cs[les][1]+=les not in truth and les in predicted;cs[les][2]+=les in truth and les not in predicted
  # Only actually audited exact count statements with a numeric displayed target establish N truth.
  vals=[stmt['total_glomeruli']for stmt in report['stmts']if type(stmt.get('total_glomeruli'))in(int,float)and rr.get('mapped_statements',{}).get(stmt['id'],{}).get('total_count_verdict')=='exact']
  if vals:
   if len(set(vals))!=1:conflicting_n+=1
   else:
    tree=pl.Tree(pred[rid]['groups']);n=tree.size(tree.top)if tree.top else None;nreports+=1;nden+=len(vals);ntp+=len(vals)*(n==vals[0])
 return {'verified_exact_thread_recovery':{**dict(thread_counts),'recall':rate(thread_counts['recovered_threads'],thread_counts['eligible_verified_exact_threads']),'definition':'Source threads whose observed lesion/presence/attribute components and positive-share judgments were all exact. Recovery uses one-to-one multiset intersection of identical lesion, polarity, explicit attribute-value set, and exact immutable statement-ID set in direct model target findings. Share/group equivalence is not evaluated. Additional model findings do not enter this recall denominator.'},'clinical_reviewed_complete_report_subset':{'counts':dict(counts),'exclusion_reasons_nonexclusive':dict(eligibility),'lesion_prf':scores(cs),'mean_sample_direct_f1':rate(sum(sample),len(sample)),'definition':'Eligible reports have completed mapped-report and mapped-statement checks within the fixed shared extracted inputs; LM-cut and statement-extraction completeness were not audited. Every frozen explicit finding has exact lesion and binary presence; no unresolved miss or same-group polarity conflict. Reference=all accepted direct positive lesions; prediction=all direct positive target findings excluding inferred-from-tree/not-mentioned. No ancestor closure on either side. Model extra positive lesions are false positives. Attributes/shares are not part of this lesion endpoint. Macro averages reference-positive lesions only. Eligibility selects accepted frozen mappings, so baseline1 is by construction and the subset has reference-selection bias.'},'clinical_audited_total_N':{'exact_statement_targets':ntp,'eligible_statement_targets':nden,'distinct_reports':nreports,'conflicting_value_reports_excluded':conflicting_n,'accuracy':rate(ntp,nden),'definition':'Model root-group biopsy N versus total_glomeruli on actually exact-rated audit statements, only when all judged statement totals within the report agree. Missing model N is incorrect. Statement targets may repeat within a report.'}}


def main():
 import argparse
 from pathlib import Path
 import json
 parser=argparse.ArgumentParser(description='Score caller-owned audited findings without model calls')
 parser.add_argument('--input',type=Path,required=True,help='JSON ids/verdicts/reports/predictions')
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args();data=json.loads(args.input.read_text())
 result=reviewed_report_metrics(data['ids'],data['verdicts'],data['reports'],data['predictions'])
 args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
 main()
