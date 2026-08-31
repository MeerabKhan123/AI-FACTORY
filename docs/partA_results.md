# PART A — Computer Vision + NLP

## Computer Vision

Task: Casting defect classification.

Classes:
- 0 = OK
- 1 = Defective

Train samples: 6633
Test samples: 715

Precision: 0.9604
Recall: 0.9095
F1: 0.9342

## NLP

Task: Maintenance text urgency analysis.

Method:
{'status': 'completed', 'task': 'Maintenance Text Urgency Classification', 'samples': 3000, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

## Integration

Computer Vision and NLP are connected at the factory workflow
level. No artificial machine/image mapping was created.

## Data Privacy

All processing uses local project files.
No dataset is uploaded or sent to a cloud service.

## Limitations

The CV baseline uses a lightweight pixel-based classifier.
The NLP component depends on the available maintenance text
labels; if labels are unavailable, transparent rule-based
urgency analysis is used.
