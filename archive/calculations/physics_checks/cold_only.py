"""Проверка без подбора по расщеплению при 10 К."""
from strain_transfer import folds,fit,read,check,save

def test():
    """Два коэффициента определяются только по холодному дублету."""
    records=[];points=[]
    for key,tr in folds().items():
        params,cost=fit(read(129),'uniform',tr,2,use_ten=False)
        row,pts=check(read(193),193,'uniform',key,2,params,cost)
        records.append(row);points.extend(pts)
        print(row,flush=True)
    save('strain_cold.csv',records)
    save('strain_cold_points.csv',points)
if __name__=='__main__':test()
