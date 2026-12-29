"""Gráficos para exposición. Los insumos se leen de outputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.colors import to_hex, LinearSegmentedColormap
from decimal import Decimal, ROUND_HALF_UP
import networkx as nx
import seaborn as sns
import numpy as np
import pandas as pd
from config import OUTPUTS_DIR as O, FIGURES_DIR, RANDOM_STATE
F=FIGURES_DIR/'final'
def read(name,index=None):
    return pd.read_csv(O/(name+'.csv'),index_col=index)
d=read('puno_enaho2024_clean')
y=d.gasto_pc
dic=read('diccionario_variables','variable')
P=read('resumen_particiones','particion')
G=read('resumen_mst','particion')
A=read('seleccion_docente_14')
E=read('seleccion_estudiante_14')
J=read('jaccard_mst_4x4',0)
L=read('jaccard_vecindario_nodos')
R=read('resultados_ml_regresion')
C=pd.concat([read('resultados_ml_clasificacion_b'+t+'c_w'+t+'c') for t in '24'],ignore_index=True)
S=read('resultados_ml_sensibilidad_outliers')
pred=read('predicciones_mlp')
for df in (C,R,S):
    df['lista']=df.Conjunto.str.split().str[0]
    df['modelo']=np.where(df.Modelo.str.startswith('MLP'),'MLP','DT')
pr=pred[R.Conjunto.iloc[1]]
s=S.query("lista=='Completas' and modelo=='MLP'").reset_index(drop=True)
cm=C.query("lista=='Estudiante' and modelo=='MLP'").iloc[0]
blue,green,gold='#52718b','#91b4a6','#bd8062'
light=LinearSegmentedColormap.from_list('suave',['#ffffff','#abccc7','#78a5bb'])
contrast=LinearSegmentedColormap.from_list('contraste',['#dd9f95','#ffffff','#92bad8'])
a_set,e_set=set(A.variable),set(E.variable)
both=sorted(a_set&e_set)
def jac(a,b):return len(a&b)/len(a|b)
def canvas(w,h,n=1,m=1):
    return plt.subplots(n,m,figsize=(w,h),layout='constrained')
def save(fig,i):
    fig.canvas.draw()
    for item in fig.findobj(Text):
        item.set_color('#000000')
    margin={1:.36,8:.28}.get(i,.18)
    fig.savefig(F/f'fig{i:02}.png',dpi=300,bbox_inches='tight',pad_inches=margin,facecolor='white')
    assert all(to_hex(t.get_color())=='#000000' for t in fig.findobj(Text))
    plt.close(fig)
def comparison(data,fields,titles,i):
    fig,axes=canvas(11,6.1,2,2)
    for ax,z,field,title in zip(axes.flat,data,fields,titles):
        for j,(name,g) in enumerate(z.groupby('modelo')):
            bars=ax.bar(np.arange(len(g))+(j-.5)*.39,g[field],.37,color=[blue,green][j],label=name)
            form='%.0f' if field in ['MAE_crudo','RMSE_crudo'] else ('%.1f' if field=='Accuracy_pct' else '%.3f')
            places={'%.0f':'1','%.1f':'0.1','%.3f':'0.001'}[form]
            labels=[str(Decimal(str(v)).quantize(Decimal(places),rounding=ROUND_HALF_UP)) for v in g[field]]
            ax.bar_label(bars,labels=labels,padding=3,fontsize=9)
        ax.set_xticks(range(len(g)),g.lista,fontsize=9)
        ax.set_ylim(0,z[field].max()*1.22)
        ax.set_title(title)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncol=2,frameon=False)
    save(fig,i)
def draw(first_only=False):
    F.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':'black','font.size':11,'axes.axisbelow':True,'axes.titlepad':9,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.1))
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.81,wspace=.23)
    a.hist(y,bins=46,color=blue)
    a.axvline(y.median(),color=gold,label=f'Mediana S/ {y.median():,.2f}')
    a.legend()
    a.set(xlabel='Gasto mensual por persona (S/)',ylabel='Hogares')
    b.boxplot([y.head(int(r.n)) if t.startswith('B') else y.tail(int(r.n)) for t,r in P.iterrows()],tick_labels=P.index,orientation='horizontal',showfliers=False)
    b.set(xlabel='S/ mensuales',title='Distribución sin puntos extremos')
    fig.canvas.draw()
    assert b.title.get_window_extent().ymax < fig.bbox.ymax
    save(fig,1)
    if first_only:
        return
    fig,a=canvas(10,3.2)
    count=dic.bloque.value_counts().sort_values()
    a.bar_label(a.barh(count.index,count,color=green),padding=4)
    a.set(xlim=(0,count.max()*1.1),xlabel='Número de predictores')
    save(fig,2)
    mats={t:read('imn_'+t,0).rename_axis(index=None,columns=None) for t in P.index}
    fig,axes=canvas(11,8,2,2)
    for a,(t,z) in zip(axes.flat,mats.items()):
        cols=z.gasto_pc.nlargest(8).index
        sns.heatmap(z.loc[cols,cols],ax=a,cmap=light,vmin=0,vmax=1)
        a.set(title=t,xlabel='',ylabel='')
        a.tick_params(axis='x',rotation=40,labelsize=9)
        a.tick_params(axis='y',rotation=0,labelsize=9)
    save(fig,3)
    fig,a=canvas(10,4)
    cols=A.variable.head(8).tolist()+['gasto_pc']
    z=(mats['B4C']-mats['W4C']).loc[cols,cols]
    sns.heatmap(z,ax=a,cmap=contrast,center=0,annot=True,fmt='.2f',annot_kws={'fontsize':9})
    a.tick_params(axis='x',rotation=35,labelsize=9)
    a.tick_params(axis='y',rotation=0,labelsize=9)
    save(fig,4)
    graphs={t:nx.from_pandas_edgelist(read('mst_edges_'+t),'u','v') for t in P.index}
    def paint(ax,g,t,pos,colors):
        nx.draw_networkx(g,pos,ax=ax,with_labels=False,node_size=[g.degree(v)*18 for v in g],node_color=[gold if v=='gasto_pc' else green if g.degree(v)>1 else blue for v in g],edge_color=colors,width=1.3)
        ax.set_title(t)
    fig,axes=canvas(11,7,2,2)
    for a,(t,g) in zip(axes.flat,graphs.items()):
        paint(a,g,t,nx.spring_layout(g,seed=RANDOM_STATE,iterations=200),'#93a8bf')
    save(fig,5)
    fig,axes=canvas(11,4,1,2)
    pos=nx.spring_layout(nx.compose(graphs['B4C'],graphs['W4C']),seed=RANDOM_STATE,iterations=250)
    for a,t,other in zip(axes,['B4C','W4C'],['W4C','B4C']):
        g=graphs[t]
        paint(a,g,t,pos,[blue if graphs[other].has_edge(u,v) else gold for u,v in g.edges])
    save(fig,6)
    fig,a=canvas(10,5)
    z=A.iloc[::-1]
    a.bar_label(a.barh(z.variable,z.Delta_25,color=blue),fmt='%.3f',padding=5)
    a.set(xlabel='Diferencia absoluta de las sumas de IMN',xlim=(0,z.Delta_25.max()*1.14))
    save(fig,7)
    fig,a=canvas(10,5.1)
    z=E.iloc[::-1]
    a.bar_label(a.barh(z.variable,z.K_total,color=[gold if c=='P1132' else green for c in z.variable]),labels=[f'K={r.K_total} ({r.N_no_hoja}/{len(P)})' for r in z.itertuples()],padding=5)
    a.set(xlim=(0,z.K_total.max()*1.26),xlabel='Grado acumulado y frecuencia de no-hoja')
    save(fig,8)
    fig,a=canvas(7.8,3.4)
    sns.heatmap(J,ax=a,annot=True,fmt='.4f',cmap=light,vmin=0,vmax=1,cbar=False)
    a.set(title='Similitud estructural entre los cuatro árboles',xlabel='',ylabel='')
    a.tick_params(rotation=0)
    save(fig,9)
    fig,a=canvas(10,4.6)
    a.axis('off')
    a.set(xlim=(-5,5),ylim=(-2.65,2.4),aspect='equal')
    for x,vals,c,title in [(-1,a_set-e_set,blue,'Docente'),(1,e_set-a_set,green,'Estudiante')]:
        a.add_patch(plt.Circle((x*1.6,.1),2.18,color=c,alpha=.13))
        a.text(x*2.1,1.68,title,ha='center',color='black',weight='bold',size=13)
        a.text(x*2.14,0,'\n'.join('    '.join(sorted(vals)[j:j+2]) for j in range(0,len(vals),2)),ha='center',va='center',linespacing=1.55)
    a.text(0,0,'\n'.join(both),ha='center',va='center',weight='bold',color='black')
    a.text(0,-2.42,f'Jaccard = {jac(a_set,e_set):.4f}     ·     Unión de {len(a_set|e_set)} variables',ha='center')
    save(fig,10)
    fig,axes=canvas(11,4,1,2)
    for a,z,title in zip(axes,[L.head(7),L.tail(7)],['Mayor estabilidad','Menor estabilidad']):
        z=z.iloc[::-1]
        a.bar_label(a.barh(z.variable,z.jaccard_vecindario,color=green),fmt='%.2f',padding=4)
        a.set(title=title,xlim=(0,1.2),xlabel='Jaccard de vecinos')
    save(fig,11)
    comparison([R]*4,['R2_crudo','R2_log','RMSE_crudo','MAE_crudo'],['R² en soles','R² en logaritmos','RMSE (S/)','MAE (S/)'],12)
    fig,(a,b)=canvas(11,3.5,1,2)
    a.scatter(pred.real,pr,s=16,color=green,alpha=.7)
    a.plot([0,pred.real.max()],[0,pred.real.max()],ls='--',color=blue)
    a.set(title='MLP Completas · Predicción',xlabel='Gasto observado (S/)',ylabel='Estimación (S/)')
    b.scatter(pr,pred.real-pr,color=blue,alpha=.7,s=16)
    b.axhline(0,ls='--',color=gold)
    b.set(title='MLP Completas · Residuos',xlabel='Estimación (S/)',ylabel='Observado menos estimado (S/)')
    save(fig,13)
    fig,axes=canvas(11,4,1,2)
    for a,field,title in zip(axes,['R2','RMSE'],['R²','RMSE (S/)']):
        a.plot(range(len(s)),s[field],marker='o',color=blue)
        a.set_xticks(range(len(s)),['Todos','Sin máx.','−1%','−2%','−5%'])
        a.set_title('MLP Completas · '+title)
        a.grid(axis='y',alpha=.25)
        a.set_ylim(0,s[field].max()*1.32)
    axes[0].text(.5,.88,f'{s.R2.iloc[0]:.4f} → {s.R2.iloc[1]:.4f}',transform=axes[0].transAxes,color='black',ha='center',weight='bold')
    save(fig,14)
    comparison([C.iloc[:8]]*2+[C.iloc[8:]]*2,['Accuracy_pct','F1']*2,['Mitades · Accuracy (%)','Mitades · F1','Extremos · Accuracy (%)','Extremos · F1'],15)
    fig,a=canvas(6,3.2)
    sns.heatmap([[cm.TN,cm.FP],[cm.FN,cm.TP]],ax=a,annot=True,fmt='d',annot_kws={'fontsize':17},cmap=light,cbar=False,xticklabels=['W2C','B2C'],yticklabels=['W2C','B2C'])
    a.set(xlabel='Grupo estimado',ylabel='Grupo observado',title=f'MLP Estudiante ({len(E)} variables)')
    a.tick_params(rotation=0)
    save(fig,16)
    fig,axes=canvas(11,4,1,2)
    for a,name in zip(axes,['Docente','Estudiante']):
        z=read('importancia_dt_'+name.lower()).nlargest(6,'importancia').iloc[::-1]
        a.bar_label(a.barh(z.variable,z.importancia*100,color=green),fmt='%.1f',padding=3)
        a.set(xlim=(0,z.importancia.max()*125),title=name,xlabel='Importancia del árbol (%)')
    save(fig,17)
if __name__=='__main__':
    draw()

