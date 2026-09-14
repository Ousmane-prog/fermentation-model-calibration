# initialisation
Datatime = [] # instant time of the CO2 measurements
tf = []       # final time of the experiment
tfpop = []    # final time of the population measurements
tfN = []      # final time of the nitrogen measurements
DataCO2 = []  # measurements of the concentration of CO2 that has been produced (cumulative CO2)
DataVCO2 = [] # CO2 production rates (calculated)
Datatimepop = [] # instant time of the population measurements
Datapop = []    # measurements of the concentration of yeast cells per liter
DataS = []      # sugar concentration (calculated)
DataTemperature=[]
Progress = []   # progression of the fermentation (in %) = 1-S/S0
S0 = []         # initial sugar concentration (calculated)
Sadd = []       # sugar concentration at the time of the nitrogen addition
tadd = []       # time at which the nitrogen has been added during the experiments. When tadd = 0 it means
                # that there was no nitrogen addition
DataN = []      # measurement of the nitrogen concentration
DatatimeN = []  # instant time of the nitrogen measurements
tfin = []
tfinpop = []
Numprofile=[]   #temperature profiles for anisothermal fermentations and 0 for isothermal ones
VCO2interp = []

DataIAA = []      # measurement of the total IAA concentration
DataIAOH = []     # measurement of the total IAOH concentration
DataEHE = []
DatatimeIAA = []  # instant time of the IAA measurements


DataIAA_aug = []      # augmented measurement of the total IAA concentration
DatatimeIAA_aug = []  # augmented instant time of the IAA measurements

# storing the data
for k in np.arange(len(ind)):
    # CO2 measurements
    Datatemp = np.loadtxt(path_data+'/CO2_'+str(no[k])+'.txt') 
    timeCO2temp = Datatemp[:,0]
    CO2temp = Datatemp[:,1]

    indtemp = CO2temp<0
    CO2temp[indtemp]=0

    VCO2temp = Datatemp[:,2]
    if Temp[k]==0: #si anisotherme
        Temperaturetemp=Datatemp[:,3]
    # computation of the initial sugar concentration
    S0temp = 2.17*max(CO2temp)
    if(VCO2temp[-1]>0.04):
        S0temp = S0_init    
    S0.append(S0temp)
    # computation of the sugar concentration
    Stemp = S0temp-2.17*CO2temp

    finterp = interpolate.interp1d(Stemp,timeCO2temp)
    if Stemp[-1]>1.5:
        tf.append(Datatemp[-1,0])
    else:
        tf.append(finterp(1.5))
    
    
    indt = timeCO2temp<tf[k]
    
    Datatime.append(timeCO2temp[indt]) 
    DataCO2.append(CO2temp[indt])
    DataVCO2.append(VCO2temp[indt])    
    DataS.append(Stemp[indt])
    if Temp[k]==0: #si anisotherme
        DataTemperature.append(Temperaturetemp[indt])
    else:
        DataTemperature.append([])
        
    # computation of the fermentation progress
    Progress.append(1-DataS[k]/S0temp)

    x = timeCO2temp[indt]
    y = VCO2temp[indt]
    if(x[0]>0):
        x=np.append(-0.001,x)
        y=np.append(y[0],y)
    if(x[-1]<tf[k]+30):
        x=np.append(x,tf[k]+30)
        y=np.append(y,y[-1])

    VCO2interp.append(interpolate.interp1d(x,y))



    if Temp[k]==0: #anisothermal fermentations
        if no[k]==23 or no[k]==35:
            Numprofile.append(1)
        if no[k]==27 or no[k]==36:
            Numprofile.append(2)
        if no[k]==28 or no[k]==31:
            Numprofile.append(3)
        if no[k]==24 or no[k]==32:
            Numprofile.append(4)
        if no[k]==29 or no[k]==37:
            Numprofile.append(5)
        if no[k]==25 or no[k]==33:
            Numprofile.append(6)
        if no[k]==30 or no[k]==38:
            Numprofile.append(7)
        if no[k]==26 or no[k]==34:
            Numprofile.append(8)
        if no[k]==20:
            Numprofile.append(9)
        if no[k]==21:
           Numprofile.append(10)
        if no[k]==22:
           Numprofile.append(11)   
           
    else:
        Numprofile.append(0)
        
        
    if(timing[k]>0):
        # timing of nitrogen addition
        finterp = interpolate.interp1d(CO2temp,timeCO2temp)
        taddtemp = finterp(timing[k])
        if(ind[k]==16):
            tadd.append(36)
        else:
            tadd.append(taddtemp)
        
        # determination of the sugar concentration at the instant of nitrogen addition
        finterp = interpolate.interp1d(timeCO2temp, Stemp)
        Saddtemp = finterp(taddtemp)      
        Sadd.append(Saddtemp)        
    if(timing[k]==0):
        tadd.append(0)
        Sadd.append(0)
    

    finterp = interpolate.interp1d(Stemp,timeCO2temp)
    if(Sfin>max(Stemp)):
        tfin.append(0)
    elif Sfin<min(Stemp):
        tfin.append(max(timeCO2temp))
    else:
        tfintemp = finterp(Sfin)
        tfin.append(tfintemp)
    
    # yeast population measurements
    if(type_pop[k]==1):
        Datatemp= np.loadtxt(path_data+'/pop_'+str(no[k])+'.txt')
        
        indt = Datatemp[:,0]<tf[k]
        Datatemp = Datatemp[indt,:]
        
        if (tadd[k]>0):
            Data_before = Datatemp[Datatemp[:,0]<tadd[k],]
            pop_before = np.max(Data_before[:,1])
            Data_after = Datatemp[Datatemp[:,0]>tadd[k],]
            pop_after = np.max(Data_after[:,1])
            Datatemp=np.concatenate((Datatemp, [[tadd[k],pop_before]]),axis=0)
            Datatemp=np.concatenate((Datatemp, [[tf[k],pop_after]]),axis=0)

        Datatemp = Datatemp[Datatemp[:, 0].argsort()]
        Datatimepop.append(Datatemp[:,0])
        Datapop.append(Datatemp[:,1]*1e9)
        tfpop.append(Datatemp[-1,0])

        argmtemp=np.argmin(np.abs(Datatimepop[k]-tfin[k]))
        if(Datatimepop[k][argmtemp]>tfin[k]):
            tfinpop.append(Datatimepop[k][argmtemp])
        elif(Datatimepop[k][argmtemp]==max(Datatimepop[k])):
            tfinpop.append(Datatimepop[k][argmtemp])
        else:
            tfinpop.append(Datatimepop[k][argmtemp+1])
    if(type_pop[k]==0):
        Datatimepop.append(0)    
        Datapop.append(0)
        tfpop.append(0)
        tfinpop.append(0)
    if(type_pop[k]==2):

        if(no[k]>=39 and no[k]<=54):
            Datatemp= np.loadtxt(path_data+'/pop_39_54.txt')
            Datapop.append(np.array([Datatemp[no[k]-39,1]*1e11,Datatemp[no[k]-39,2]*1e11,Datatemp[no[k]-39,2]*1e11]))
            Datatimepop.append(np.array([tadd[k],(tadd[k]+tf[k])/2,tf[k]]))
            tfpop.append(tf[k])
            tfinpop.append(tf[k])
        else:
            Datatimepop.append(0)    
            Datapop.append(0)
            tfpop.append(0)
            tfinpop.append(0)

    # nitrogen measurements
    if(type_N[k]==1):
        Datatemp= np.loadtxt(path_data+'/N_'+str(no[k])+'.txt')
        
        indt = Datatemp[:,0]<tf[k]
        Datatemp = Datatemp[indt,:]
        
        if (tadd[k]>0):
            Datatemp=np.concatenate((Datatemp, [[tadd[k],Nadd[k]]]),axis=0)
            Datatemp=np.concatenate((Datatemp, [[tadd[k]*0.99,0]]),axis=0)
        Datatemp=np.concatenate((Datatemp, [[0,N0[k]]]),axis=0)
        Datatemp=np.concatenate((Datatemp, [[tf[k]*1.1,0]]),axis=0)
        Datatemp = Datatemp[Datatemp[:, 0].argsort()]

        DatatimeN.append(Datatemp[:,0])    
        DataN.append(Datatemp[:,1])
        tfN.append(Datatemp[-1,0])    

    if(type_N[k]==0):
        DatatimeN.append(0)    
        DataN.append(0)
        tfN.append(0)
    if(type_N[k]==2):
        DatatimeN.append(0)    
        DataN.append(0)
        tfN.append(0)

    # IAA measurements
    # order in the file : 'Ethyl Acetate','Ethyl hexanoate',
    # 'Ethyl octanoate','Isoamyl acetate','Isoamylalcool',
    # 'Isobutanol', 'Propanol'

    if(type_aromes[k]==1):
        Datatemp= genfromtxt(path_data+'/Aromes_'+str(no[k])+'.txt', delimiter=" ", filling_values=0)
        
        indt = Datatemp[:,0]<tf[k]
        Datatemp = Datatemp[indt,:]
        
        timeIAAtemp = Datatemp[:,0]
        IAAtemp = Datatemp[:,4]
        IAOHtemp = Datatemp[:,5]
        EHEtemp = Datatemp[:,2]
        DatatimeIAA.append(timeIAAtemp) 
        DataIAA.append(IAAtemp)
        DataIAOH.append(IAOHtemp)
        DataEHE.append(EHEtemp)
        
        Datatemp= genfromtxt(path_data+'/Aromes_'+str(no[k])+'.txt', delimiter=" ", filling_values=0)

        indt = Datatemp[:,0]<tfin[k]
        Datatemp = Datatemp[indt,:]
        IAAfin=Datatemp[-1,4]

        timeIAAtemp = Datatemp[:,0]
        IAAtemp = Datatemp[:,4]
        timeIAAtemp=np.append(timeIAAtemp,tfin[k]+35)
        timeIAAtemp=np.append(timeIAAtemp,tfin[k]+70)
        timeIAAtemp=np.append(timeIAAtemp,tfin[k]+105)
        IAAtemp=np.append(IAAtemp,IAAfin)
        IAAtemp=np.append(IAAtemp,IAAfin)
        IAAtemp=np.append(IAAtemp,IAAfin)


        DatatimeIAA_aug.append(timeIAAtemp) 
        DataIAA_aug.append(IAAtemp)
        
    if(type_aromes[k]==0):
        DatatimeIAA.append(0) 
        DataIAA.append(0)
        DataIAOH.append(0)
        
