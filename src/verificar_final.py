"""Control del PDF compilado y de sus fuentes."""
from figuras_final import *
from PIL import Image
import subprocess,re
pdf=O.parent/'report/informe_enaho_puno_final.pdf'
tex=pdf.with_suffix('.tex').read_text(encoding='utf8')
txt=subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode('utf8')
assert '??' not in txt
for x in ['01','02','12']:assert 'P1171$'+x in txt
dataset=(O.parent/'dataset_enaho.url.txt').read_text(encoding='utf-8-sig').strip()
assert tex.count(r'\url{'+dataset+'}')==3
assert re.sub(r'\s','',txt).count(dataset)==3
pages=txt.split('\f')
assert 'Resumen' not in pages[0] and 'Dataset:' in pages[0]
assert 'Resumen' in pages[1] and 'Palabras clave' in pages[1]
assert 'Índice general' in pages[2] and 'Introducción' in pages[3]
assert 'MIEPERHO' in txt and 'GASHOG1D' in txt and '×' in txt
wc=d.tail(int(P.loc['W4C','n']))
assert wc.P107B1.nunique(dropna=False)==1
assert f'P107B1 vale {wc.P107B1.iloc[0]:.0f} en todo el grupo' in ' '.join(txt.split())
gloss=txt.split('Glosario de códigos INEI')[-1]
assert gloss.count('D/E')==len(a_set&e_set)
for code in set(dic.index)-a_set-e_set:
    if re.search(r'(?m)^\s*'+re.escape(code)+r'\s+',gloss):
        assert re.search(r'(?m)^\s*'+re.escape(code)+r'\s+–',gloss),code
for i in range(1,18):
    file=F/f'fig{i:02}.png'
    assert file.name in tex
    with Image.open(file) as img:
        assert all(round(x)==300 for x in img.info['dpi'])
        img.verify()
def flat(line):return re.sub(r'\s','',line)
def check(t,cells):
    needle=flat(''.join(map(str,cells)))
    page=next(p for p in txt.split('\f') if 'Tabla '+str(t)+':' in p)
    assert sum(flat(line)==needle for line in page.splitlines())==1,(t,needle)
assert len(R)==8 and len(s)==5 and len(C)==16
assert (R.RMSE_crudo>=R.MAE_crudo).all()
assert re.search(r'RMSE\s*\(S/\)\s*MAE\s*\(S/\)',txt.split('Tabla 7:')[1].split('Completas')[0])
for t in R.itertuples():
    check(7,[t.Conjunto.replace(' vars',''),t.modelo,f'{t.R2_crudo:.4f}',f'{t.RMSE_crudo:.2f}',f'{t.MAE_crudo:.2f}',f'{t.R2_log:.4f}'])
    if t.modelo=='MLP':
        e=pred.real-pred[t.Conjunto]
        assert np.isclose(np.sqrt((e**2).mean()),t.RMSE_crudo,atol=.005,rtol=0)
        assert np.isclose(abs(e).mean(),t.MAE_crudo,atol=.005,rtol=0)
        print(t.lista,round(np.sqrt((e**2).mean()),2),round(abs(e).mean(),2))
for cut,t in zip(['Todos','Sin máximo','Sin el 1%','Sin el 2%','Sin el 5%'],s.itertuples()):
    check(8,[cut,t.n_eval,f'{t.R2:.4f}',f'{t.RMSE:.2f}',f'{t.MAE:.2f}'])
for t in C.itertuples():
    assert t.TN+t.FP+t.FN+t.TP==t.n_test
    assert round(100*(t.TN+t.TP)/t.n_test,2)==t.Accuracy_pct
    check(9,[t.Tarea.split()[0]+'/'+t.Tarea.split()[2],t.Conjunto.replace(' vars',''),t.modelo,f'{t.Accuracy_pct:.2f}',f'{t.Precision:.4f}',f'{t.Recall:.4f}',f'{t.F1:.4f}',f'{t.TN}/{t.FP}/{t.FN}/{t.TP}'])
print('OK: 29 filas, 17 figuras,',txt.count('\f'),'páginas,',pdf.stat().st_size,'bytes')

