“Generates x,y grid from input height and width”

meshplotx,meshploty=np.empty([46,30,60]),np.empty([46,30,60])
for mshind in range(46):
    linsptrialy=np.linspace(0,inputraw_lstm[(600+mshind),0,3]/100,30)
    linsptrialx=np.linspace(0,inputraw_lstm[(600+mshind),0,4]/200,60)
    meshplotx[mshind],meshploty[mshind]=np.meshgrid(linsptrialx,linsptrialy)

“Generates average field”

%%time
Ttil_padded_avg,Mtil_padded_avg=np.empty([46,1221]),np.empty([46,1221])
Ttil_avg,Mtil_avg=np.empty([46,1221]),np.empty([46,1221])
transTtil_padded_avg,transMtil_padded_avg=np.empty([46,1221]),np.empty([46,1221])
transmulthTtil_padded_avg,transmulthMtil_padded_avg=np.empty([46,1221]),np.empty([46,1221])
transedTtil_padded_avg,transedMtil_padded_avg=np.empty([46,1221]),np.empty([46,1221])
transedmulthTtil_padded_avg,transedmulthMtil_padded_avg=np.empty([46,1221]),np.empty([46,1221])
rawdatT_avg,rawdatM_avg=np.empty([46,1221]),np.empty([46,1221])
for csind in range(46):
    area=scipy.integrate.simpson(scipy.integrate.simpson(np.ones_like(meshplotx[csind]), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)
    for tind in range(1221):
        Ttil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(Ttil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        Ttil_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(Ttil_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transTtil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transmulthTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transmulthTtil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transedTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transedTtil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transedmulthTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transedmulthTtil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        rawdatT_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(rawdatT_test[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        Mtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(cltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        Mtil_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(cltil_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transcltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transmulthMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transmulthcltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transedMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transedcltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        transedmulthMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transedmulthcltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
        rawdatM_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(rawdatcl_test[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
    print(csind)

“Generates contour plots “ 

figsp,axsp=plt.subplots(nrows=1,ncols=3,figsize=(16,2))
valspind=30
tstind=730
vmin,vmax=np.min(rawdatT_test[valspind][tstind]-273.15),np.max(rawdatT_test[valspind][tstind]-273.15)
norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
levels = np.linspace(vmin, vmax, 21)
axsp[0].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,transedTtil_padded_dec[valspind][tstind]-273.15,cmap='plasma',levels=20)
axsp[1].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,transedmulthTtil_padded_dec[valspind][tstind]-273.15,cmap='plasma',levels=20)
cbT=axsp[2].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,rawdatT_test[valspind][tstind]-273.15,cmap='plasma',levels=20)
cbar = figsp.colorbar(cbT, ax=axsp, location='right', shrink=0.9, pad=0.02)
figsp.savefig(r'Plots/TransedTspatwor.svg',dpi=300,format='svg',bbox_inches="tight", transparent=True)
