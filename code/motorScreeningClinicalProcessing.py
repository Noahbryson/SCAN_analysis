import os
from pathlib import Path
from src.SCAN_SingleSessionAnalysis import *
import matplotlib.pyplot as plt
import sys
from PyBrain.modules.VERA_PyBrain import PyBrain
from src.functions.graphics import default_gradient
from electrosurf.surface_projection import projectAtlas, Atlas  


import platform
localEnv = platform.system()
userPath = Path(os.path.expanduser('~'))
if localEnv == 'Windows':
    dataPath = userPath / r"Box\Brunner Lab\DATA\SCAN_Mayo"
else:
    dataPath = userPath/"Library/CloudStorage/Box-Box/Brunner Lab/DATA/SCAN_Mayo"


# SUBJECT = 'BJH079_postRF'
# SUBJECT = 'SLCH034-postRF'
SUBJECT = 'DSMC003'
# SUBJECT = 'SLCH034'
# SUBJECT = 'BJH041'
GAMMA_RANGE = [70,170]
# BRAIN_TYPE = "MNIbrain_destrieux"
# BRAIN_TYPE = "aparc.a2009s"
BRAIN_TYPE = "patient_brain"
# BRAIN_TYPE = "MNIbrain"
# SESSION = 'pre_ablation'
# SESSION = 'post_ablation'
SESSION = 'aggregate_allContra'
if SESSION.find('imagery')>-1:
    print('Motor Imagery Session')
    EPOCH_EMG = False
else:
    EPOCH_EMG = True
LAPLACIAN = False
BIPOLAR = True
LOAD_DATA= True
SAVE_OUTPUTS = True
ERP_FLAG = True
EXPORT_ERP_STRUCT=False
SIDE = 'both'
EFFECT_LABEL = 'r-sq'

aggpath = dataPath / 'Aggregate' / f'{SUBJECT}_{SESSION}'
motor_export_path = dataPath / 'Aggregate' / 'task_power' /f'{SUBJECT}_{SESSION}'
if BIPOLAR:
    reref = 'bipolar'
elif LAPLACIAN:
    reref = 'laplacian'
else:
    reref = 'common'

bp = dataPath/SUBJECT/'brain'/f'{BRAIN_TYPE}.mat'
# brain = PyBrain(bp,subject=subject,brainName=brainType)
# brain._makeBipolarElectrodes()
# brain = PyBrain(bp,subject=subject,brainName=brainType,bipolar=bipolar,laplacian=laplacian)
try: #Generation of brain if the file exists, if not data will be parsed as is
    brain = PyBrain(bp,subject=SUBJECT,brainName=BRAIN_TYPE,bipolar=BIPOLAR,laplacian=LAPLACIAN,loadMapping=True)
    print(f'\nLoaded {BRAIN_TYPE} for {SUBJECT} from {bp}\n')
    
    electrodemap,regionsLocs = brain._get_ROI_map()
    centralSulcusInfo = [[i,brain.regionColors[j]] for j,i in enumerate(brain.regions) if i.lower().find('central')>-1]
    plottingRegions = []
    for idx,i in enumerate(brain.regions):
        if i.lower().find('central')>-1:
                # plottingRegions.append([i,brain.regionColors[idx]])
                plottingRegions.append([i,[.7,.09,.09]])
        else:
                plottingRegions.append([i,[.9,.9,.9]])
                # plottingRegions.append([i,[.6,.6,.6]])
    SIDE = 'both'
    brainFlag = True
    
    ROIs = [i for i in brain.regions if i.lower().find('central')>-1]
    ROIs.extend(['G_front_inf-Opercular','G_insular_short'])
    brain.get_ROI_electrodes(ROIs,savename='Motor-Strip')

    ROIs = [i for i in brain.regions if i.lower().find('precentral')>-1]
    ROIs.extend(['S_central'])
    brain.get_ROI_electrodes(ROIs,savename='precentral&central')
    
    
except Exception as err:
    brainFlag = False
    print(err)
    brain = None
    print('brain path not valid')

brainFlag = False
print(f'Running Analysis on Patient: {SUBJECT}\nsession: {SESSION}')
if SUBJECT == 'BJH041':
    remove = ['OR']
else: remove=[]
a = SCAN_SingleSessionAnalysis(dataPath,SUBJECT,SESSION,remove_trajectories=remove,
    load=LOAD_DATA,plot_stimuli=True,gammaRange=GAMMA_RANGE,refType=reref,epoch_by_movement=EPOCH_EMG)

if EPOCH_EMG:
    a.plot_session_EMG()
    a.plot_session_EMG_motor_onsets(True)
# plt.show()
a.save_movement_latencies()
a.plot_movement_latencies()
plt.show(block=False)


if ERP_FLAG: a.run_ERP_processing(show=False,save=True,beta=True,export=EXPORT_ERP_STRUCT)

r_sq, p_vals, U_res, d_res,roc_res = a.task_power_analysis(save=SAVE_OUTPUTS,makePlots=SAVE_OUTPUTS)


if EFFECT_LABEL == 'r-sq': metric = r_sq
if EFFECT_LABEL == 'd': metric = d_res
if EFFECT_LABEL == 'roc': metric = roc_res
a.export_task_power(EFFECT_LABEL,metric,p_vals,motor_export_path)


sig_chans, nonsig_chans, channel_descriptions = a.returnSignificantLocations(p_vals,alpha=0.05)
metric =r_sq
EFFECT_LABEL = 'r_sq'
datasubset = sig_chans

shared_rep = a.shared_representation(metric,sig_chans)

intereffectors, channel_classifcation, nonspecifics = a.parse_results_for_triple_responders(metric,[],
                        save=SAVE_OUTPUTS,label='significant',thresh=.1,comparison='')
channel_classifcation_out = []
if brainFlag:
    electrodemap,regionsLocs = brain._get_ROI_map()
    for i in channel_classifcation:
        if i in sig_chans:
            channel_classifcation_out.append(f'{i},{channel_classifcation[i]},1,{electrodemap[i]}\n')
        else: 
            channel_classifcation_out.append(f'{i},{channel_classifcation[i]},0,{electrodemap[i]}\n')
else:    
    for i in channel_classifcation:
        if i in sig_chans:
            channel_classifcation_out.append(f'{i},{channel_classifcation[i]},1,{shared_rep[i]}\n')
        else: 
            channel_classifcation_out.append(f'{i},{channel_classifcation[i]},0,ns\n')
with open(aggpath/'channel_classifications.csv','w') as fp:
    fp.write('channel,class,significant,region\n')
    fp.writelines(channel_classifcation_out)
intereffectors = [i.replace('_','') for i in intereffectors]
nonspecifics = [i.replace('_','') for i in nonspecifics]

cmap_resolution=1

tuning_colors,target_colors = default_gradient(cmap_resolution,run_circular=False)
tuning,chan_tuning_colors,angle_key, color_array = a.somatotopic_tuning(r_sq,tuning_colors=tuning_colors,plotCMAP=True)
colorLab = list(angle_key.keys())
labColor = [i['color'] for i in angle_key.values()]
t_ = [[i,j['color']] for i,j in angle_key.items()]
t_names = [i[0] for i in t_]
t_colors = [i[1] for i in t_]
allChans = tuning['channel'].to_list()




showFlag = True
if brainFlag and showFlag:
    allChans_idx = brain._getElectrodeIndexFromLabels(labels=allChans)
    v1=brain.generateAxis(1)
    v1,_=brain.plotBrainVolume(v1,0.05,color=[1,1,1],side=SIDE)
    v1=brain._plotBrainRegions(v1,regions=[i[0] for i in centralSulcusInfo], colors=[i[-1] for i in centralSulcusInfo],opacity=.2,side=SIDE)
    
    nonspecifics_locs = [electrodemap[i] for i in nonspecifics]
    intereffector_locs = [electrodemap[i] for i in intereffectors]
    print(channel_classifcation)
    print('intereffectors')
    for i,j in zip(intereffectors,intereffector_locs):
            print(i,': ',j)
    print('\n\nnonspecifics')
    # non_specific= ['inter','foot-face','hand-face','hand-foot']
    # multiMotor = [[i,j] for i,j in channel_classifcation.items() if j in non_specific]
    # targets = []
    
    # for i,j in zip(multiMotor,nonspecifics_locs):
    #         # if j.find('precentral')>-1 or j.find('S-central')>-1:
    #         if j.find('central')>-1:
    #             print(i[0],': ',j,' ',i[1])
    #             targets.append(i[0])
    non_specific= ['inter','foot-face','hand-face','hand-foot']
    multiMotor = [[i,j] for i,j in channel_classifcation.items() if j in non_specific]
    targets = []
    for i in (multiMotor):
        print(i[0],': ',i[1])
        targets.append(i[0])
    
    targetIdx = brain._getElectrodeIndexFromLabels(labels=intereffectors)
    targetIdx.extend( brain._getElectrodeIndexFromLabels(labels=nonspecifics))
    targetIdx = brain._getElectrodeIndexFromLabels(labels=targets)
    v1,aa=brain.plot_electrodes_on_volume(v1,electrodeSubset=targetIdx,side=SIDE,color=(0,1,1))
    targetIdx = brain._getElectrodeIndexFromLabels(labels=intereffectors)
    v1,ab=brain.plot_electrodes_on_volume(v1,electrodeSubset=targetIdx,side=SIDE,color=(1,1,0))
    v1.show()
    targets = intereffectors
    targetIdx = brain._getElectrodeIndexFromLabels(labels=targets)
    
    rma_vol=brain.generateAxis()
    rma_vol=brain._plotBrainRegions(rma_vol,regions=[i[0] for i in plottingRegions], 
            colors=[i[-1] for i in plottingRegions],opacity=0.7,side=SIDE)
    rma_vol=brain._plotBrainRegions(rma_vol,regions=[i[0] for i in centralSulcusInfo], 
            colors=[i[-1] for i in centralSulcusInfo],opacity=1,side=SIDE)
    targetIdx = brain._getElectrodeIndexFromLabels(labels=intereffectors)
    rma_vol,ab=brain.plot_electrodes_on_volume(rma_vol,electrodeSubset=targetIdx,side=SIDE,color=(1,1,0))

    # rma_vol=brain._plotEffectOnVolume()
    
    rma_vol.show_axes()
    
    rma_vol.show()
    # v1.show()
else:
    print('intereffectors')
    for i in intereffectors:
            print(i)
    print('\n\nnonspecifics')
    non_specific= ['inter','foot-face','hand-face','hand-foot']
    multiMotor = [[i,j] for i,j in channel_classifcation.items() if j in non_specific]
    targets = []
    for i in (multiMotor):
        print(i[0],': ',i[1])
        targets.append(i[0])
    
plt.show()