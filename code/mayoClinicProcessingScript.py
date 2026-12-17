import os
from pathlib import Path
from src.SCAN_SingleSessionAnalysis import *
import matplotlib.pyplot as plt
import sys
from PyBrain.modules.VERA_PyBrain import PyBrain
from src.functions.graphics import default_gradient
from collections import defaultdict

import platform
localEnv = platform.system()
userPath = Path(os.path.expanduser('~'))
if localEnv == 'Windows':
    dataPath = userPath / r"Box\Brunner Lab\DATA\SCAN_Mayo"
else:
    dataPath = userPath/"Library/CloudStorage/Box-Box/Brunner Lab/DATA/SCAN_Mayo"

subjects = [i.name for i in dataPath.glob('Mayo_*/')]


subjects = ["Mayo_TEL","Mayo_TPS","Mayo_TYH","Mayo_TYL","Mayo_USB","Mayo_VLB"]

# subjects = ["Mayo_RSM","Mayo_SPK","Mayo_TOS","Mayo_WRS"]
# subjects = ["Mayo_WRS"]

GAMMA_RANGE = [70,170]
BRAIN_TYPE = "patient_brain"
LAPLACIAN = False
BIPOLAR = True
LOAD_DATA_FLAG=True
SAVE_FLAG = True
ERP_FLAG = False
SHOW_FLAG = False

OVERWRITE_FLAG = True

EFFECT_LABEL = 'r-sq'
side = 'both'

if BIPOLAR:
    reref = 'bipolar'
elif LAPLACIAN:
    reref = 'laplacian'
else:
    reref = 'common'

error_log = {}

success_log = defaultdict(list)
for SUBJECT in sorted(subjects):
    sessions = [i.name for i in Path(dataPath/SUBJECT).glob(f'{SUBJECT}*/')]
    for SESSION in sessions:
        aggpath = dataPath / 'Aggregate' / f'{SUBJECT}_{SESSION}'
        bp = dataPath/SUBJECT/'brain'/f'{BRAIN_TYPE}.mat'
        if False:
            # brain = PyBrain(bp,subject=subject,brainName=brainType)
            # brain._makeBipolarElectrodes()
            # brain = PyBrain(bp,subject=subject,brainName=brainType,bipolar=bipolar,laplacian=laplacian)
            # try: #Generation of brain if the file exists, if not data will be parsed as is
            #     brain = PyBrain(bp,subject=subject,brainName=brainType,bipolar=bipolar,laplacian=laplacian,loadMapping=True)
            #     print(f'\nLoaded {brainType} for {subject} from {bp}\n')
                
            #     electrodemap,regionsLocs = brain._get_ROI_map()
            #     centralSulcusInfo = [[i,brain.regionColors[j]] for j,i in enumerate(brain.regions) if i.lower().find('central')>-1]
            #     plottingRegions = []
            #     for idx,i in enumerate(brain.regions):
            #         if i.lower().find('central')>-1:
            #                 # plottingRegions.append([i,brain.regionColors[idx]])
            #                 plottingRegions.append([i,[.7,.09,.09]])
            #         else:
            #                 plottingRegions.append([i,[.9,.9,.9]])
            #                 # plottingRegions.append([i,[.6,.6,.6]])
            #     side = 'both'
            #     brainFlag = True
                
            #     ROIs = [i for i in brain.regions if i.lower().find('central')>-1]
            #     ROIs.extend(['G_front_inf-Opercular','G_insular_short'])
            #     brain.get_ROI_electrodes(ROIs,savename='Motor-Strip')

            #     ROIs = [i for i in brain.regions if i.lower().find('precentral')>-1]
            #     ROIs.extend(['S_central'])
            #     brain.get_ROI_electrodes(ROIs,savename='precentral&central')
                
                
            # except Exception as err:
                # print(err)
            # print('brain path not valid')
            pass
        brainFlag = False
        brain = None
        data_save_root = dataPath/'Aggregate'/'task_power'
        data_out = data_save_root/f'{SUBJECT}_{SESSION}'
        if not os.path.exists(aggpath/'channel_classifications.csv') or OVERWRITE_FLAG:
            print(f'Running Analysis on Patient: {SUBJECT}\nsession: {SESSION}')
            try:
                if SUBJECT == 'BJH041':
                    remove = ['OR']
                else: remove=[]
                a = SCAN_SingleSessionAnalysis(dataPath,SUBJECT,SESSION,remove_trajectories=remove,
                    load=LOAD_DATA_FLAG,plot_stimuli=False,gammaRange=GAMMA_RANGE,refType=reref)

                a.plot_session_EMG_motor_onsets(save=True)
                if 1:
                    # a.plot_movement_latencies()
                    
                    a.save_movement_latencies()
                    # plt.show(block=False)
                    if ERP_FLAG:
                        a.run_ERP_processing(plot=True,save=True,show=False)
                    r_sq, p_vals, U_res, d_res,roc_res = a.task_power_analysis(save=SAVE_FLAG,makePlots=SAVE_FLAG)
                    sig_chans, nonsig_chans, channel_descriptions = a.returnSignificantLocations(p_vals,alpha=0.05)
                    
                    if EFFECT_LABEL == 'r-sq': metric = r_sq
                    if EFFECT_LABEL == 'd': metric = d_res
                    if EFFECT_LABEL == 'roc': metric = roc_res
                    a.export_task_power(EFFECT_LABEL,metric,p_vals,data_out)
                    print(f'exported {SUBJECT}: {SESSION} task power .json file')
                    
                    datasubset = sig_chans
                    intereffectors, channel_classifcation, nonspecifics = a.parse_results_for_triple_responders(metric,[],
                                            save=SAVE_FLAG,label='significant',thresh=.1,comparison='')
                    channel_classifcation_out = []
                    if brainFlag:
                        electrodemap,regionsLocs = brain._get_ROI_map()
                        for i in channel_classifcation:
                            if i in sig_chans:
                                channel_classifcation_out.append(f'{i},{channel_classifcation[i]},1,{electrodemap[i]}\n')
                            else: 
                                channel_classifcation_out.append(f'{i},{channel_classifcation[i]},0,{electrodemap[i]}\n')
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
                    shared_rep = a.shared_representation(metric,sig_chans)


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
                    success_log.update({SUBJECT:[SESSION]})
            except Exception as err:
                print(err)
                print(f'aborting {SESSION}')
                error_log[SESSION] = str(err)
            plt.close('all')
        else:
            print(f'{SESSION}: subject-session already analyzed')    
            success_log.update({SUBJECT:[SESSION]})
import json
with open('mayo_errorlog.json','w') as fp:
    json.dump(error_log,fp)
with open('mayo_successlog.json','w') as fp:
    json.dump(success_log,fp)
