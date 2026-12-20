import React from 'react'

const percent = value => value == null ? '—' : `${(value * 100).toFixed(1)}%`
const count = value => value == null ? '—' : Number(value).toLocaleString()

export default function ModelManagement({models}) {
  return <>
    <div className="page-heading">
      <div>
        <span className="eyebrow">MODEL EVALUATION</span>
        <h1>Inspection models</h1>
        <p>Models available for product inspection and their measured test results.</p>
      </div>
    </div>
    <div className="notice">Metrics use MVTec AD test images. Exploratory candidate comparisons reused this set, so final model selection needs new independent images. The synthetic demo model has no industrial evaluation.</div>
    {models.length === 0 && <section className="panel">No trained models are available yet.</section>}
    <div className="model-list">
      {models.map(model => {
        const m = model.evaluation
        return <section className="panel" key={model.category}>
          <div className="panel-heading">
            <div><h3>{model.category.replaceAll('_', ' ')}</h3><p>{model.method || 'Patch kNN'} · {model.demo ? 'Synthetic demonstration' : 'Category model'}</p></div>
            <span className="model-status">{m ? 'Evaluated' : 'No measured evaluation'}</span>
          </div>
          {m ? <>
            <p className="model-provenance">{model.evaluation_dataset} · {count(m.samples)} test images · {count(model.training_images)} normal training images</p>
            <div className="model-metrics">
              {[
                ['Accuracy', percent(m.accuracy)], ['Precision', percent(m.precision)],
                ['Recall', percent(m.recall)], ['F1 score', percent(m.f1)],
                ['Image average precision', percent(m.image_average_precision)],
                ['Image AUROC', percent(m.image_auroc)],
                ['Mean mask IoU', percent(m.mean_mask_iou)],
                ['False positive rate', percent(m.false_positive_rate)],
                ['False negative rate', percent(m.false_negative_rate)],
                ['Mean processing', `${Number(m.mean_processing_ms).toFixed(1)} ms`],
                ['Training time', model.training_seconds == null ? '—' : `${model.training_seconds} s`]
              ].map(([label, value]) => <div key={label}><small>{label}</small><b>{value}</b></div>)}
            </div>
            {m.confusion_matrix && <p className="model-provenance">Confusion matrix: TN {m.confusion_matrix.true_negative}, FP {m.confusion_matrix.false_positive}, FN {m.confusion_matrix.false_negative}, TP {m.confusion_matrix.true_positive}. Positive means defective.</p>}
            <small>Evaluated {model.evaluated_at ? new Date(model.evaluated_at).toLocaleString() : 'date unavailable'}. Scores describe this test set; validate on your production images before operational use.</small>
          </> : <p className="model-provenance">Train and evaluate this category with the local CLI to publish measured results here.</p>}
          {model.classification && <div className="classifier-summary">
            <h3>Defect type classifier</h3>
            {model.classification.status === 'evaluated' ? <>
              <p>Image-level labels from a separate stratified training and validation split. The classifier chooses the closest known category-specific type; unknown types are unsupported. Its score is uncalibrated.</p>
              <div className="model-metrics">
                <div><small>Validation accuracy</small><b>{percent(model.classification.accuracy)}</b></div>
                <div><small>Macro F1</small><b>{percent(model.classification.macro_f1)}</b></div>
                <div><small>Validation images</small><b>{count(model.classification.validation_samples)}</b></div>
                <div><small>Defect classes</small><b>{count(model.classification.labels.length)}</b></div>
              </div>
            </> : <p>{model.classification.reason}</p>}
          </div>}
        </section>
      })}
    </div>
  </>
}
