import json
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
m=json.load(open('results/metrics.json')); styles=getSampleStyleSheet(); body=styles['BodyText']; body.leading=15
story=[]
def p(s): story.append(Paragraph(s,body)); story.append(Spacer(1,9))
def h(s):
    if s == 'Works Cited': story.append(PageBreak())
    story.append(Paragraph(s,styles['Heading1']))
def img(path,w=6.5,h=2.6): story.append(Image(path,width=w*inch,height=h*inch)); story.append(Spacer(1,8))
story += [Spacer(1,2*inch),Paragraph('Detecting Credit Card Fraud with Machine Learning',styles['Title']),Spacer(1,.4*inch),Paragraph('Raymundo Munoz Cuevas',styles['Heading2']),Paragraph('ITCS 3156 - Introduction to Machine Learning',body),Paragraph('November 2026',body),PageBreak()]
h('Introduction')
p('Fraud detection requires finding rare suspicious transactions without overwhelming investigators with false alerts. This project compares logistic regression and gradient boosting on a labeled credit card transaction dataset. Precision, recall and F1 are emphasized because accuracy alone can look high when almost every transaction is legitimate.')
h('Data and exploration')
p(f'The Kaggle dataset provides separate training and test files (Nandania). The training file contains {m["train_rows"]:,} transactions, including {m["train_fraud"]:,} fraud cases ({m["train_rate"]:.2%}); the test file contains {m["test_rows"]:,} transactions, including {m["test_fraud"]:,} fraud cases ({m["test_rate"]:.2%}). These counts meet the sample and feature requirements. The data are simulated; conclusions may not transfer directly to a real financial institution. The selected input columns had {m["missing_train"]} missing training values.')
img('results/exploration.png')
p('The class count plot shows the severe imbalance. The amount distributions are displayed on a log scale because transaction values are skewed. The distributions overlap, so amount alone cannot perfectly separate the classes.')
h('Preprocessing and methods')
p('The provided test file was held out. The training file was split into 80% fitting and 20% validation sets with stratification and random seed 42. We derived transaction hour, weekday, age, log amount, log city population, and latitude and longitude differences between customer and merchant. Category and gender were one-hot encoded; numerical features were median-imputed and standardized using only fitting data. Names, card numbers, addresses, transaction identifiers and the target were excluded from predictors. Coordinates are differences in degrees, not true geographic distances.')
p('Logistic regression provides an interpretable linear baseline; balanced class weights compensate for the scarcity of fraud. Histogram gradient boosting can learn nonlinear relationships and interactions. Both implementations use scikit-learn (Pedregosa et al.). Each model was fitted on the fitting partition. A threshold from 0.01 to 0.99 in steps of 0.01 was selected to maximize validation F1, then evaluated once on the provided test set. No hyperparameter search or test-set threshold tuning was performed.')
h('Results and analysis')
rows=[['Model','Threshold','Precision','Recall','F1','Avg. precision','ROC AUC']]
for name,r in m['results'].items(): rows.append([name]+[f'{r[k]:.3f}' for k in ['threshold','precision','recall','f1','average_precision','roc_auc']])
t=Table(rows,repeatRows=1,colWidths=[125,54,55,48,40,78,55]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce8ef')),('GRID',(0,0),(-1,-1),.4,colors.grey),('FONTSIZE',(0,0),(-1,-1),8),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('BOTTOMPADDING',(0,0),(-1,-1),7)])); story.append(t); story.append(Spacer(1,12))
img('results/comparison.png',6,3.4)
p('At the selected thresholds, logistic regression identified 1,432 fraud cases, missed 713, and generated 5,932 false alerts. Gradient boosting identified 1,634, missed 511, and generated 401 false alerts. Gradient boosting improved both precision and recall here, consistent with nonlinear patterns being useful. Despite similar ROC AUC values, average precision differs greatly; precision-recall measures are especially informative for rare events (Saito and Rehmsmeier). The lower fraud rate in the test set also affects precision.')
p('These results depend on one validation split and a simulated dataset. The provided test period differs from the training period, but repeated customers or merchants may appear across splits; thus this is not a test of performance on entirely new customers. A random validation split may be optimistic for a time-dependent task. Future work should use chronological validation, evaluate stability across periods and groups, consider investigation costs, and assess performance on real data before deployment.')
h('Conclusion')
p('Gradient boosting performed best on the held-out data, reaching 0.782 F1 and 0.803 precision. The comparison illustrates that an apparently strong ROC AUC can coexist with many false alerts, and that threshold choice and class imbalance matter for fraud detection. Further validation is needed before treating the model as operational.')
h('Works Cited')
p('Nandania, Kaushal. “Credit Card Fraud Detection.” <i>Kaggle</i>, https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection. Accessed 28 Nov. 2026.')
p('Pedregosa, Fabian, et al. “Scikit-learn: Machine Learning in Python.” <i>Journal of Machine Learning Research</i>, vol. 12, 2011, pp. 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html.')
p('Saito, Takaya, and Marc Rehmsmeier. “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.” <i>PLOS ONE</i>, vol. 10, no. 3, 2015, e0118432. https://doi.org/10.1371/journal.pone.0118432.')
h('Acknowledgment and source code')
p('OpenAI ChatGPT assisted with code, analysis and drafting. The dataset and scikit-learn tools are credited above. The source code is in the accompanying project repository; a public GitHub URL must be added after the repository is published.')
def footer(c,doc): c.setFont('Helvetica',8); c.drawRightString(7.8*inch,.45*inch,str(doc.page))
SimpleDocTemplate('Fraud_Detection_Report.pdf',pagesize=(612,792),rightMargin=54,leftMargin=54,topMargin=50,bottomMargin=50).build(story,onFirstPage=footer,onLaterPages=footer)
