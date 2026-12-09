"""Workforce Intelligence: aggregate analytics and fictional scenario research demo."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from workforce_core import load_assets, evaluate, importance, scenario, BASE, FACTORS, NAMES, TARGET

st.set_page_config(page_title='Workforce Intelligence',page_icon='◈',layout='wide')
TEAL='#087f83'; GOLD='#d69a42'; NAVY='#142c40'
st.markdown('''<style>
.block-container{max-width:1280px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(118deg,#122c3c,#185c62);border-radius:20px;padding:2rem 2.3rem;color:white;margin-bottom:1.25rem;border:1px solid #387b7c}
.hero .eyebrow{color:#9ae4da;font-size:.72rem;letter-spacing:.16em;font-weight:700}
.hero h1{color:#fff;font-size:clamp(1.9rem,4vw,2.8rem);letter-spacing:-.04em;margin:.6rem 0;padding:0;line-height:1.1}
.hero p{color:#d3eceb;max-width:780px;margin:0;line-height:1.65}
[data-testid="stMetric"]{border-radius:14px;padding:.9rem 1rem;min-height:104px}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-.035em}
[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.2)}
.stButton button,.stDownloadButton button{border-radius:9px}
</style>''',unsafe_allow_html=True)

def hero(section,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">WORKFORCE INTELLIGENCE / {section}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value,border=True)

def chart(fig,height=335):
    fig.update_layout(height=height,margin=dict(l=15,r=15,t=25,b=20),legend_title_text='',font=dict(size=13))
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False})

def pct(x): return f'{x:.1%}'

@st.cache_resource
def assets(): return load_assets()
@st.cache_data
def evaluation():
    d,m,s=assets(); return evaluate(d,m,s)

try:
    df,model,scaler=assets()
except Exception as exc:
    st.error('Could not load repository dataset and model. Check the file paths and pinned dependencies.'); st.exception(exc); st.stop()

st.sidebar.markdown('### ◈ Workforce Intelligence')
st.sidebar.caption('PEOPLE ANALYTICS • RESEARCH LAB')
page=st.sidebar.radio('Workspace',['Overview','Explore data','Scenario lab','Explainable AI','Model performance','Methodology'],label_visibility='collapsed')
st.sidebar.divider()
st.sidebar.markdown('**Random Forest · 200 trees**')
st.sidebar.caption('Educational demonstration only. No real employee profiling, hiring, firing, promotion or other employment decisions. Scores are not calibrated probabilities.')
st.sidebar.markdown('[Source code](https://github.com/caroline-18/Employee-Retention-XAI)')

if page=='Overview':
    hero('OVERVIEW','Understand the patterns behind attrition.','An interactive research dashboard combining workforce data, predictive modelling and transparent model interpretation.')
    ev=evaluation()
    metrics([('Dataset records',f'{len(df):,}'),('Observed leave rate',pct(df[TARGET].mean())),('Test accuracy',pct(ev['accuracy'])),('ROC-AUC',f"{ev['auc']:.3f}")])
    a,b=st.columns([1,1.3])
    with a:
        st.subheader('Observed outcomes')
        counts=df[TARGET].map({0:'Stay',1:'Leave'}).value_counts().rename_axis('Outcome').reset_index(name='Records')
        fig=px.pie(counts,names='Outcome',values='Records',hole=.68,color='Outcome',color_discrete_map={'Stay':TEAL,'Leave':GOLD});fig.update_traces(textinfo='percent+label');chart(fig)
    with b:
        st.subheader('Attrition by joining cohort')
        cohorts=df.groupby('JoiningYear')[TARGET].agg(['mean','size']).reset_index().rename(columns={'mean':'Leave rate','size':'Records'});fig=px.bar(cohorts,x='JoiningYear',y='Leave rate',hover_data=['Records'],color_discrete_sequence=[TEAL]);fig.update_yaxes(tickformat='.0%');fig.update_xaxes(type='category');chart(fig)
    st.subheader('Explore the research')
    st.markdown('Use **Explore data** for aggregate comparisons, **Scenario lab** for fictional what-if experiments, and **Explainable AI** to inspect the model’s global feature importance.')
    st.info('Observed outcomes are historical dataset labels, not current workforce measurements. Associations do not establish causality.')

elif page=='Explore data':
    hero('DATA EXPLORER','Discover workforce patterns.','Filter the educational dataset and compare aggregate outcomes. No individual records are displayed or exported.')
    a,b,c=st.columns(3)
    cities=a.multiselect('City',sorted(df.City.unique()),default=sorted(df.City.unique()))
    years=b.multiselect('Joining cohort',sorted(df.JoiningYear.unique()),default=sorted(df.JoiningYear.unique()))
    tiers=c.multiselect('Payment tier',sorted(df.PaymentTier.unique()),default=sorted(df.PaymentTier.unique()))
    d=df[df.City.isin(cities)&df.JoiningYear.isin(years)&df.PaymentTier.isin(tiers)]
    if d.empty: st.info('No records match these filters.'); st.stop()
    metrics([('Matching records',f'{len(d):,}'),('Observed leave rate',pct(d[TARGET].mean())),('Mean engagement',f'{d.EngagementScore.mean():.1f}'),('Mean satisfaction',f'{d.SatisfactionLevel.mean():.2f}')])
    x=st.selectbox('Compare by',['City','JoiningYear','PaymentTier','Education','Training Participation','Survey Response'])
    agg=d.groupby(x)[TARGET].agg(Records='size',Leaves='sum',Leave_rate='mean').reset_index();agg=agg[agg.Records>=10].copy();agg[x]=agg[x].astype(str)
    if not agg.empty:
        fig=px.bar(agg,x=x,y='Leave_rate',hover_data=['Records','Leaves'],color_discrete_sequence=[TEAL]);fig.update_yaxes(tickformat='.0%',title='Observed leave rate');chart(fig)
        st.dataframe(agg,width='stretch',hide_index=True,column_config={'Leave_rate':st.column_config.NumberColumn('Leave fraction',format='%.3f')})
        st.download_button('Download aggregate comparison',agg.to_csv(index=False),'workforce_aggregates.csv','text/csv')
    else: st.info('No group contains at least 10 records.')
    st.caption('Groups with fewer than 10 records are omitted from comparisons. Filtered summary statistics are descriptive, not causal.')
    a,b=st.columns(2)
    for col,field in [(a,'EngagementScore'),(b,'SatisfactionLevel')]:
        with col:
            st.subheader(NAMES[field]);tmp=d.assign(Outcome=d[TARGET].map({0:'Stay',1:'Leave'}));chart(px.histogram(tmp,x=field,color='Outcome',barmode='overlay',opacity=.65,color_discrete_map={'Stay':TEAL,'Leave':GOLD},nbins=20))

elif page=='Scenario lab':
    hero('SCENARIO LAB','Experiment with hypothetical changes.','Compare two fictional workforce scenarios. A fixed reference profile keeps all other inputs constant.')
    st.warning('Research sandbox only. Do not enter or evaluate real employees. The original model includes demographic attributes; this demo does not offer real-person inputs or bulk scoring.')
    a,b=st.columns(2)
    def controls(col,label,prefix,defaults):
        with col:
            st.subheader(label)
            out=BASE.copy()
            out['WorkloadIndex']=st.slider('Workload index',0.,1.,defaults[0],.01,key=prefix+'w')
            out['EngagementScore']=st.slider('Engagement score',17.,99.,defaults[1],1.,key=prefix+'e')
            out['SatisfactionLevel']=st.slider('Satisfaction level',.35,5.,defaults[2],.05,key=prefix+'s')
            out['Training Participation']=st.selectbox('Training participation',['Completed','In Progress','Not Started'],index=defaults[3],key=prefix+'t')
            out['Survey Response']=st.selectbox('Survey response',['Negative','Neutral','Positive'],index=defaults[4],key=prefix+'r')
            return out
    base=controls(a,'Scenario A','a',(.43,65.,2.5,1,1));other=controls(b,'Scenario B','b',(.30,85.,3.5,0,2))
    p,q,delta=scenario(base,other,model,scaler)
    metrics([('Scenario A model score',pct(p)),('Scenario B model score',pct(q)),('Difference',f'{(q-p)*100:+.1f} pp')])
    st.subheader('One-factor sensitivity')
    st.caption('Each bar changes only one input from A to its value in B. Effects may interact and do not necessarily sum to the total difference. This is not a SHAP explanation or causal estimate.')
    fig=px.bar(delta,y='Factor',x='Change (pp)',orientation='h',color_discrete_sequence=[TEAL]);fig.add_vline(x=0,line_color='gray');chart(fig)
    with st.expander('Fixed fictional background and complete inputs'):
        st.dataframe(pd.DataFrame({'Scenario A':base,'Scenario B':other}).astype(str),width='stretch')
    result=pd.DataFrame([{'Fictional scenario':'A','Model score':p},{'Fictional scenario':'B','Model score':q}]);st.download_button('Download fictional comparison',result.to_csv(index=False),'fictional_scenario_comparison.csv','text/csv')

elif page=='Explainable AI':
    hero('MODEL INTERPRETATION','What does the model use?','Explore the Random Forest’s global impurity-based feature importance.')
    group=importance(model,scaler); group['Feature']=group.Feature.map(lambda x:NAMES.get(x,x));n=st.slider('Number of features',5,len(group),10)
    fig=px.bar(group.head(n).sort_values('Importance'),x='Importance',y='Feature',orientation='h',color_discrete_sequence=[TEAL]);fig.update_xaxes(tickformat='.0%');chart(fig,460)
    st.dataframe(group,width='stretch',hide_index=True,column_config={'Importance':st.column_config.NumberColumn('Importance',format='%.4f')})
    st.info('One-hot feature importances are summed to their source variable. Importance measures model reliance, not whether a feature increases attrition or causes it. Impurity importance can favor high-cardinality variables. The original model includes age and gender; this model is not suitable for employment decisions.')
    st.download_button('Download global feature importance',group.to_csv(index=False),'feature_importance.csv','text/csv')

elif page=='Model performance':
    hero('VALIDATION','Evaluate the saved model.','Metrics are recomputed on the notebook’s reconstructed 30% stratified test split, using the original model and scaler.')
    ev=evaluation(); metrics([('Accuracy',pct(ev['accuracy'])),('ROC-AUC',f"{ev['auc']:.3f}"),('Leave recall',pct(ev['recall'])),('Leave F1',pct(ev['f1']))])
    metrics([('Test records',f"{ev['n']:,}"),('Leave precision',pct(ev['precision'])),('Balanced accuracy',pct(ev['balanced'])),('Always-stay baseline',pct(ev['baseline']))])
    a,b=st.columns(2)
    with a:
        st.subheader('Confusion matrix');fig=px.imshow(ev['matrix'],x=['Stay','Leave'],y=['Stay','Leave'],text_auto=True,color_continuous_scale=['#e7f1f1',TEAL],labels={'x':'Predicted','y':'Actual','color':'Records'});chart(fig)
    with b:
        st.subheader('ROC curve');fig=px.line(ev['roc'],x='False positive rate',y='True positive rate',color_discrete_sequence=[TEAL]);fig.add_shape(type='line',x0=0,x1=1,y0=0,y1=1,line=dict(dash='dash',color='gray'));fig.update_xaxes(range=[0,1]);fig.update_yaxes(range=[0,1]);chart(fig)
    st.subheader('Classification report');st.dataframe(ev['report'].round(4),width='stretch');st.caption('The notebook applies SMOTE before cross-validation and selects models using the test results. This is a reconstructed research split, not independent external validation. Duplicate records and the origin of engineered fields also require further audit.')

else:
    hero('METHODOLOGY','From data to interpretation.','A reproducible educational demonstration of the original Employee Retention XAI project.')
    st.markdown('''1. **Data:** 4,653 historical records with 18 input variables and a binary leave/stay target.
2. **Encoding:** one-hot encoding with the first category dropped; the deployment aligns columns to the saved scaler.
3. **Split:** 70/30 stratified split, random state 42.
4. **Training:** SMOTE on training records, StandardScaler, Random Forest and GridSearchCV.
5. **Inference:** reuse the saved 200-tree model and fitted scaler; no training on app startup.
6. **Interpretation:** global impurity importance and fictional one-factor sensitivity experiments.''')
    st.subheader('Limitations');st.markdown('''- This is a research demonstration, not an employment decision system.
- The original dataset includes age and gender. Fairness, calibration and generalization have not been established.
- SMOTE and scaling were applied before tuning cross-validation, which may bias CV results. Model choice also used test-set performance.
- Feature associations and scenario sensitivities are not causal. Scores are uncalibrated.
- The dataset's provenance and engineered fields require verification before any real-world use.''')
    st.markdown('[View the original project repository](https://github.com/caroline-18/Employee-Retention-XAI)')
