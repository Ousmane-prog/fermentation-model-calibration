
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as scint
import scipy.optimize as scop
from scipy import misc
import matplotlib.colors as colors 
import matplotlib.cm as cmx 
import time
from drawnow import drawnow    
from scipy.optimize import fmin 
from scipy.optimize import minimize
import math
from tempfile import TemporaryFile
from scipy import interpolate
from numpy import genfromtxt
from past.builtins import execfile
import pickle
import numpy.random as npr

# ******************************************************
#    IDENTIFICATION D'UN MODELE ISOTHERME
# ******************************************************

# fermentations isothermes à différentes températures

n18=np.array([5,6,9,10])
n28=[7,8,11,12]
n23=[1,2,4,13]

no=[1,2,3,4,6,7,9,10,11,12,20]  #pour la calibration, le reste est pour la validation
nval=[5,8,13,21,22]       #pour la validation

method_name = 'Nelder-Mead' # 'Nelder-Mead' or 'Powell'
#method_name= 'Powell'

# path to the folder where the data are stored
path_data = './donnees'


# Available experiments
# ----------------------

# Theoretical value of the initial sugar concentration
S0_init     = 200

Infoset    = np.loadtxt(path_data+'/Info_dataset.txt')

# indices of the available experiments
ind0       = Infoset[:,0];
ind0 	   = ind0.astype(int)
ind0 	   = ind0.tolist()


#function used in the simulation


def FunctionSomme(S, coeff_kS,forme):
    o =0
    if forme=='poly':
        for k  in range(np.size(coeff_kS)):
            o += (S**k)*coeff_kS[k] 
    if forme=='Hill':
        o=coeff_kS[0]*S**coeff_kS[2]/(coeff_kS[1]**coeff_kS[2]+S**coeff_kS[2])
    if forme=='Michaelis-menten':
        o=S/(coeff_kS[0]+S)
    if forme=='anti Michaelis-menten':
        o=coeff_kS[0]/(coeff_kS[0]+S)    
    if forme=='bosse':
        z=(S-coeff_kS[1])/coeff_kS[2]
        o=coeff_kS[0]/(1+z**2)
    if forme=='exp':
        o=coeff_kS[0]*np.exp(-coeff_kS[1]*S)
    if forme=='saturation':
        o=coeff_kS[0]**coeff_kS[1]/(coeff_kS[0]**coeff_kS[1]+S**coeff_kS[1])
    if forme=='anti-Hill':
        o=coeff_kS[0]*coeff_kS[1]**coeff_kS[2]/(coeff_kS[1]**coeff_kS[2]+S**coeff_kS[2])
    if forme=='bosse exp':
        o=coeff_kS[0]*S*np.exp(-S/coeff_kS[1])
    if forme=='Hill3':
        o=coeff_kS[0]*S**3/(0.2**3+S**3)
    return o
def FunctionTemp(T,tempref,coeff_kT,forme):
    o=0
    if forme=='poly':
        o+=1
        for k  in range(np.size(coeff_kT)):
            o += ((T-tempref)**(k+1))*coeff_kT[k] 
    if forme=='bosse exp':
        o=T/tempref *np.exp(-(T-tempref)*coeff_kT[0])
    if forme=='Arrhenius':
        o =  np.exp(-coeff_kT[0]*((1/T)- (1/tempref)))
    if forme=='Sharpe-Schoolfield':
        s = 1+np.exp(-coeff_kT[1]*(1/tempref - 1/coeff_kT[2]))
        o = s *  np.exp(-coeff_kT[0]*(1/T- 1/tempref))/(1+np.exp(-coeff_kT[1]*(1/T- 1/coeff_kT[2])))
    return o
# Initialisation of constant
# --------------------------

# starting time
t0 = 0

#temperature of reference
tempref=23
# Parameters of the model
# ----------------------

file_path = './param_CCM_model.pickle'

# Open the file in binary mode
with open(file_path, 'rb') as file:    
    # Deserialize and retrieve the variable from the file
    paramval_step5 = pickle.load(file)
    
# Model parameters
paramval={}
paramval['B0']=paramval_step5['B0']*1e9

# hB
paramval['coeff_hB']=paramval_step5['coeff_hS'].copy()
paramval['coeff_hB'][0]=paramval['coeff_hB'][0]*1e11

kB24 = (paramval_step5['coeffb_kB']*(24-paramval_step5['coeffTmin_kB'])*(1-np.exp(paramval_step5['coeffc_kB']*(24-paramval_step5['coeffTmax_kB']))))**2
if (24<paramval_step5['coeffTmin_kB']):
    kB24=0
if (24>paramval_step5['coeffTmax_kB']):
    kB24=0    
paramval['coeff_hB'][0]=paramval['coeff_hB'][0]*kB24
    
# kB
paramval['coeffb_kB']=paramval_step5['coeffb_kB']
paramval['coeffTmin_kB']=paramval_step5['coeffTmin_kB']
paramval['coeffc_kB']=paramval_step5['coeffc_kB']
paramval['coeffTmax_kB']=paramval_step5['coeffTmax_kB']

paramval['coeffb_kB']=paramval['coeffb_kB']/np.sqrt(kB24)
    
# hNtr
paramval['coeff_hNtr']=paramval_step5['coeff_kS'][1]

# MuN
paramval['Kn']=paramval_step5['Kn']
paramval["KNI"]=paramval_step5['KNI']
paramval["alphaN"]=paramval_step5['alphaN']
paramval['Kn0']=paramval_step5['k3']*1e-12

kN24 = paramval_step5['coeff1_kTN']+paramval_step5['coeff2_kTN']*24+paramval_step5['coeff3_kTN']*24**2
paramval['Kn0']=paramval['Kn0']*kN24

# kN
paramval['coeff1_kTN']=paramval_step5['coeff1_kTN']/kN24
paramval['coeff2_kTN']=paramval_step5['coeff2_kTN']/kN24
paramval['coeff3_kTN']=paramval_step5['coeff3_kTN']/kN24

# kCO2
kCO2func24=paramval_step5['coeff1_kCO2']+paramval_step5['coeff2_kCO2']*24
paramval['coeff1_kCO2']=paramval_step5['coeff1_kCO2']/kCO2func24
paramval['coeff2_kCO2']=paramval_step5['coeff2_kCO2']/kCO2func24


# kNtr
kNtrfunc24 = paramval_step5['coeff1_kNtr']+paramval_step5['coeff2_kNtr']*24
paramval['coeff1_kNtr']=paramval_step5['coeff1_kNtr']/kNtrfunc24
paramval['coeff2_kNtr']=paramval_step5['coeff2_kNtr']/kNtrfunc24


# nuS
paramval['coeff_nuS']=paramval_step5['coeff_nuS'].copy()
paramval['coeff_nuS'][0]=paramval['coeff_nuS'][0]*paramval_step5['coeff_kS'][0]*1e11*kNtrfunc24*kCO2func24



#hP
paramval['transition']=0
nbcoeff_transi=1


#hIAA
paramval['coeff_hIAA']=0
nbcoeff_hIAA=1

paramval['eta']=1
paramval['V']=1


#temperature parameters of aroma dynamics: to calibrate now

paramval['coeff_kIAA']=[0]
nbcoeff_kIAA=3


# Maximal value of the sugar concentration 
Smax = S0_init*1.1
Sfin= 5
# Parameters used for the optimization


# Name of the model parameters
param_ini = ["B0","coeff_hB","coeffb_kB","coeffTmin_kB","coeffc_kB","coeffTmax_kB","coeff_hNtr", "Kn", "KNI","alphaN", "Kn0", "coeff1_kTN", "coeff2_kTN","coeff3_kTN","coeff1_kCO2","coeff2_kCO2","coeff1_kNtr","coeff2_kNtr","coeff_nuS","coeff_hIAA","transition",'eta','V','coeff_kIAA','eta']

# Initial values of the model parameters
param_ini_val =[]

for iloop in range(len(param_ini)):
    param_ini_val.append(paramval[param_ini[iloop]])
    
    
#Parameters to identify
paramAidentif=['transition', 'coeff_hIAA','coeff_kIAA'] 







#poids
poidsintegral=1
poidsfinal=0
# Restriction to the set of experiments considered for the optimisation/simulation
# -------------------------------------------------------------------------------

# number of curve considered for the simulation
nbexp     = len(no) 

ind = []
for k in range(nbexp):
    indi = ind0.index(no[k])
    ind.append(indi)

# value of initial nitrogen concentration for each experiment
N0          = Infoset[ind,1]/1000
timing      = Infoset[ind,2]
# quantity (in g/L) of nitrogen added
Nadd        = Infoset[ind,3]/1000
# Temperature at which the experiments have been performed
Temp        = Infoset[ind,4]
type_CO2    = Infoset[ind,5]
type_pop    = Infoset[ind,6]
type_N      = Infoset[ind,7]
type_aromes = Infoset[ind,8]

# number of experiments taken into account for the simulation/optimisation
nbcurve= len(ind)
# Parameters used for the plot of the figures
values = range(len(ind)*4) 
jet = cm = plt.get_cmap('jet') 
cNorm  = colors.Normalize(vmin=0, vmax=values[-1])
scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)

# Data
# ----
execfile('data.py')

# Function used for the simulation
# --------------------------------

# Expression of the ethanol concentration depending on the sugar concentration
# and the initial sugar concentration
def ExprE(S, S0):
    a = np.zeros(len(S))
    for k in range(len(S)):
        a = 0.464*(S0 - S[k]) 
    return a 

# Expression of the function f(S) which represents the part of the nitrogen
# consumed by the yeast that is used for their growth (the other part is used for the 
# synthesis of transporters)


# Function of the second member of the model: this is the model of Malherbe
# but with a different equation for the biomass, which is now a fraction of the 
# nitrogen consumption whih depends on the sugar concentration (indeed the expression
# of the gene for the transporter synthesis depends on the sugar concentration)
def fermenter(x, t, S0, paramval1,tf,tadd,Naj,Tempval,Datat,Datay): 
    N = x[0] # Nitrogen 
    B = x[1] # Biomass
    Ntr = x[2] # Ntr
    CO2 = x[3] # CO2
    D=x[4]
    Enz = x[5] # Enzyme
    IAA = x[6] # IAA 
    
    if Tempval == 0: #anisotherme
        Tval =  np.interp(t,Datat,Datay)
    else:  #isotherme
        Tval = Tempval
    
        
    S=max(S0-2.17*CO2,0) #conversion CO2 en sucre 
    if D<0:
        D=0
    #CCM Temperature functions
    kB = (paramval1['coeffb_kB']*(Tval-paramval1['coeffTmin_kB'])*(1-np.exp(paramval1['coeffc_kB']*(Tval-paramval1['coeffTmax_kB']))))**2
    kTN = paramval1['coeff1_kTN']+paramval1['coeff2_kTN']*Tval+paramval1['coeff3_kTN']*Tval**2
    kNtr = paramval1['coeff1_kNtr']+paramval1['coeff2_kNtr']*Tval
    kCO2 = paramval1['coeff1_kCO2']+paramval1['coeff2_kCO2']*Tval    
    
    # expression of f(S), the fraction of nitrogen used for the growth of the yeast
    coeffhB=paramval1['coeff_hB']
    hB = coeffhB[0]*S/(coeffhB[1]+S) 
    
    coeffhNtr=paramval1['coeff_hNtr']
    hNtr = np.exp(-coeffhNtr*S) 

    coeffnus = paramval1['coeff_nuS']
    nuS = coeffnus[0]*S/(S+coeffnus[1]+coeffnus[2]*S*(CO2**coeffnus[3]))
    
    # nitrogen consumption rate
    MuN = (paramval1['Kn0']*N)/(N+paramval1['Kn']+paramval1['KNI']*N*abs(CO2)**paramval1['alphaN']) 
    #temperature dependant functions

    kIAA=FunctionTemp(Tval, tempref, paramval1['coeff_kIAA'], 'Sharpe-Schoolfield')


    #Enzym and aroma kinetics
    transi=FunctionSomme(S, paramval1['transition'], 'anti Michaelis-menten')

    MM=Enz*FunctionSomme(D, paramval1['coeff_hIAA'], 'Hill3')
    
    # initialisation of the derivative vector
    dx = np.zeros(7) 
    
    # Equation of the nitrogen concentration
    dx0 = -kTN*B*MuN
    
    # Equation of the biomass concentration 2
    dx1 = -dx0*hB*kB
   
    # Equation of Ntr
    dx2 = -dx0*hNtr*kNtr
    
    # Equation of CO2
    dx3 = kCO2*nuS*Ntr 
    
    #ACoA equation
    dx4=transi*dx3-MM*kIAA -D

    # Equation of the enzyme concentration
    dx5 =(-dx0)*transi 
    # Equation of the IAA concentration
    dx6 = MM*kIAA
    
    
    dx[0]=dx0
    dx[1]=dx1
    dx[2]=dx2
    dx[3]=dx3
    dx[4]=dx4
    dx[5]=dx5
    dx[6]=dx6

    
    return dx 

# Functions used for the minimisation
# -----------------------------------
def fonctiong(i,y,t,Data_t,Data): #distance entre données simulées (y) et données réelles (Data) au point t_i
    f = np.interp(Data_t[i], t, y)
    return ((Data[i]- f)**2) 

# cost function for the minimisation
def fonctionh(y,t,tf,Data_t,Data): 
    Somme = 0
    Somme_den = 0
    for i in range(len(Data)-1):
        if Data_t[i+1] <= tf:
            Delta = Data_t[i+1] - Data_t[i]
            Trapeze = Delta*0.5*(fonctiong(i+1,y,t,Data_t,Data)+fonctiong(i,y,t,Data_t,Data))
            Somme += Trapeze
            Trapeze = Delta*0.5*((Data[i+1])**2+(Data[i])**2)
            Somme_den +=Trapeze
    if tf==0:
        res = 0
    else:
        res = (Somme/Somme_den)*(1/tf)
    return res

def simul(param_opt):
    # Simulation of the model with optimized or not-optimized parameters values
    # -------------------------------------------------------------------------
    # initialisation of the parameters
    # * loop on the initial parameters values
    paramval1 = {}
    for k in range(len(param_ini)):
        paramval1[param_ini[k]]=param_ini_val[k]


    # * loop on the optimized parameters values
    nn=0
    for k in range(len(paramAidentif)):
        if paramAidentif[k] == 'coeff_kIAA':
            paramval1[paramAidentif[k]] =np.hstack([param_opt[nn:nn+nbcoeff_kIAA]])
            nn+=nbcoeff_kIAA

        if paramAidentif[k]== 'transition':
            paramval1[paramAidentif[k]] =np.hstack([param_opt[nn:nn+nbcoeff_transi]])
            nn+=nbcoeff_transi

        if paramAidentif[k]== 'coeff_hIAA':
            paramval1[paramAidentif[k]] =np.hstack([param_opt[nn:nn+nbcoeff_hIAA]])
            nn+=nbcoeff_hIAA
        if paramAidentif[k]== 'eta':
            paramval1[paramAidentif[k]] =param_opt[nn]
            nn+=1
        if paramAidentif[k]== 'V':
            paramval1[paramAidentif[k]] =param_opt[nn]
            nn+=1


    # simulation of the model
    simut = [] 
    simuy = [] 
    
    for k in np.arange(len(ind)): # loop on the experiments

        sucre0 = S0[k]
        x0 = np.array([N0[k],1e9,0,0,0,0,0])

        if (tadd[k] <tf[k])and (tadd[k]>0): # case where there is a nitrogen addition
                
            # Simulation 1: before the nitrogen addition
            #Time vector 
            t1 = np.arange(t0, tadd[k], 0.01) 
            # numerical simulation of the model 
            y1 = scint.odeint(fermenter,x0,t1,args=(sucre0, paramval1, tf[k],tadd[k],Nadd[k],Temp[k],Datatime[k],DataTemperature[k])) 

            # Simulation 2: after the nitrogen addition
            # initial conditions
            x0 = np.copy(y1[-1,:])
            x0[0] = x0[0]+Nadd[k]

            # time vector 
            t2 = np.arange(tadd[k],tf[k]+105,0.01) 
            # numerical simulation of the model 
            y2 = scint.odeint(fermenter,x0,t2,args=(sucre0, paramval1,tf[k],tadd[k],Nadd[k],Temp[k],Datatime[k],DataTemperature[k]))  
            
            # concatenation of the 2 simulation results
            t=np.hstack([t1,t2]) 
            y=np.vstack([y1,y2]) 
        else: # case where there is no nitrogen addition

            # We only make one simulation
            # Time vector 
            t = np.arange(t0, tf[k]+105, 0.01)  
            # numerical simulation of the model 
            y = scint.odeint(fermenter,x0,t,args=(sucre0, paramval1, tf[k],tadd[k],Nadd[k],Temp[k],Datatime[k],DataTemperature[k])) 

        # backup of the simulation results
        simut.append(t) 
        simuy.append(y)


    return simut, simuy, paramval1

# Function to be minimized
def cmin(param): 

    simut, simuy, paramval1 = simul(param)

    # Plot of the results
    def draw_fig():
        for k in np.arange(nbcurve): 
            colorVal = scalarMap.to_rgba(values[k*4])
            plt.plot(simut[k],simuy[k][:,-1],color=colorVal) 
            plt.plot(DatatimeIAA_aug[k], DataIAA_aug[k], 'o', color=colorVal)
  
    #drawnow(draw_fig)
    # Computation of the value of the cost-function
    c=0

    
    for k in np.arange(nbcurve):
        tt=simut[k]
        
        if(type_aromes[k]==1): #mesure en continu
            vv=simuy[k][:,-1]  
            c +=  fonctionh(vv,tt,tf[k],DatatimeIAA[k],DataIAA[k])*poidsintegral #erreur intégrale
            c += fonctiong(-1,vv,tt,DatatimeIAA_aug[k],DataIAA_aug[k])*poidsfinal #erreur valeur finale
    
    
    # print of the parameters values and the cos-function value
    print("Parameters:",param)
    print("Cost function:",c) 
    return c



# Optimization
# ------------

print('optimisation')
bounds=[(0,400),(0,5),(0,200),(0,600),(18,50)]
#res2 = scop.differential_evolution(cmin,bounds=bounds)
param0=[50,0.45,50,150,30]
res2 = minimize(cmin, param0,bounds=bounds,method=method_name,options={'xatol':1e-4,'maxiter': 5e3, 'maxfev':5e3})
print(res2)
param_opt =res2.x
print(res2.message)



#simut, simuy, paramval1 = simul(param_opt)

simut, simuy, paramval1 = simul(param_opt)

cmin(param_opt)

    
# Plot of the simulation results
# ------------------------------

# T=np.linspace(18,28,100)
# kIAA=np.array([FunctionTemp(t, tempref, paramval1['coeff_kIAA'], 'Sharpe-Schoolfield') for t in T])
# plt.plot(T,kIAA,label='kIAA')
# plt.legend()
# plt.show()

for k in np.arange(len(ind)):  # loop on the experiments
    vv=simuy[k][:,-1] 
    tt=simut[k]
    print('erreur fermentation n°' +str(ind[k]+1) +' ='  +str(tfin[k]*100*fonctionh(vv,tt,tf[k],DatatimeIAA_aug[k],DataIAA_aug[k])))

    colorVal = scalarMap.to_rgba(values[k*4])

    fig, axs = plt.subplots(2, 2)

    # Plot of the enzym
    axs[0, 0].plot(simut[k], simuy[k][:, 5], label='enzym' +
                   str(ind[k]), color=colorVal)

    axs[0, 0].set_title('Enzym')

    axs[0, 1].plot(simut[k], simuy[k][:, 4], label='enzym' +
                   str(ind[k]), color=colorVal)

    axs[0, 1].set_title('D')

    # Plot of the IAA
    axs[1, 1].plot(simut[k], simuy[k][:, 6], label='IAA' +
                   str(ind[k]), color=colorVal)
    if (type_aromes[k] == 1):
        axs[1, 1].plot(DatatimeIAA_aug[k], DataIAA_aug[k], 'o', color=colorVal)
    axs[1, 1].set_title('IAA')

    plt.title('temp: '+str(Temp[k]) + ' exp n°: ' + str(no[k]))


plt.show()

