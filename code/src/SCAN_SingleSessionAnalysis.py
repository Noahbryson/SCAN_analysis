import json
import os
import csv
from pathlib import Path
import scipy.io as scio
import scipy.stats as stats
import pandas as pd
from .functions.filters import *
import distinctipy
import math
from collections import defaultdict
import pickle
import seaborn as sns
import re
from typing import Optional, Hashable, Dict
from matplotlib.figure import Figure
import matplotlib.axes as mpl_axes
from sklearn import metrics
from sklearn.cluster import KMeans
from .functions.stat_methods import mannwhitneyU, cohendsD, calc_ROC, geometric_mean,kde,euclidean_distance, signed_cross_correlation, angle_3D, angle_distances_3D
from .modules.stimulusPresentation import format_Stimulus_Presentation_Session
from .modules.response_datastructs import ERP_struct, export_ERP_Obj
from PyBrain.modules.VERA_PyBrain import PyBrain


def natural_sort_key(value: str) -> list:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


class SCAN_SingleSessionAnalysis(format_Stimulus_Presentation_Session):
    def __init__(self,path:str or Path,subject:str,sessionID:str,fs:int=2000,load=True,epoch_by_movement:bool=True,plot_stimuli:bool=False,gammaRange=[65,115],refType: str='common',remove_trajectories:list[str]=[]) -> None: # type: ignore
        """
        Module containing functions for single session analysis of BCI2000 SCAN task

        Parameters
        ----------
        path: str or Path
            path to SCAN experiment data repository for each participant.
        subject: str
            subject ID
        session: str
            name of the session targeted for analysis. typical values are pre_ablation and post_ablation
        fs: int
            sampling frequency of the data, default is 2000 -> will deprecate and automate in the future.
        load: bool
            load saved datastructure of preprocessed data to speed up run-time. set to false if reprocessing is needed.
            see self._processSignals
        epoch_by_movement: bool, default = True
            determine wheter or not movement trials are epoched via EMG onset of via stimulus onset.
        """
        if type(path) == str:
            path = Path(path)
        print(f'')
        self.main_dir = path
        self.subject = subject
        self.sessionID = sessionID
        self.aggregate_results_dir = path / 'Aggregate'            
        self.muscleMapping = defaultdict(list)
        if os.path.exists(self.main_dir/self.subject/'muscle_mapping.csv'):
            with open(self.main_dir/self.subject/'muscle_mapping.csv', 'r') as fp:
                reader = csv.reader(fp)
                rowList = [[i for i in row] for row in reader]
            for row in rowList:
                self.muscleMapping[row[0]].append(row[1:])
            for i,j in self.muscleMapping.items():
                remap = []
                for entry in j:
                    if isinstance(entry,list): 
                        s=entry[0]
                    else:
                        s = entry
                    numstrip = re.sub(r"[^a-zA-Z]+$", "", s)
                    remap.append(numstrip)
                self.muscleMapping[i] = remap
            print(f'loaded muscle mapping from file: {self.muscleMapping}')
        else:
            self.muscleMapping = {'1_Hand':['wristExtensor', 'ulnar'], '3_Foot':['TBA'],'2_Tongue':['tongue']}
            print(f'using default muscle mapping: {self.muscleMapping}')
        self.subjectDir = path / subject / sessionID
        dataLoc = self.subjectDir / 'preprocessed'
        self.saveRoot = self.subjectDir / 'analyzed'
        if sessionID.find('aggregate')>-1:
            HDF = True
        else:
            HDF = False
        self.gammaRange = gammaRange
        super().__init__(dataLoc,subject,plot_stimuli=plot_stimuli,HDF=HDF)
        if self.fs is None:
            self.fs = fs
            print(f'set fs to {self.fs} Hz')
        else:
            print(f'loaded fs from file, set to {self.fs} Hz')
        self.epoch_info = self.epochStimulusCode_SCANtask(plot_stimuli)
        self._verifyEpochValidity()
        self.colorPalletBest = [(62/255,108/255,179/255), (27/255,196/255,225/255), (129/255,199/255,238/255),(44/255,184/255,149/255),(0,129/255,145/255), (193/255,189/255,47/255),(200/255,200/255,200/255)]
        self.data = self._processSignals(load,refType)
        
        self.replace_temp_ch_strings()
        if self.subject.find('Mayo')>=0:
            self._audit_muscle_mapping()
        
        self.remove_trajectory(remove_trajectories)
        # self.session_info.data = self.getBroadBandGamma(gammaType='wide')
        # self.sessionEMG = self.data['EMG']
        self.data['sEEG'], self.ref = self.remove_references()
        
        self.ERP_epochs = self._epochERPs()
        self.task_epochs = self._epochData('move')
        self.rest_epochs = self._epochData('rest')
        self.motor_onset,self.latencies = self._EMG_activity_epochs(testplots=False)
        self.task_epochs,self.rest_epochs = self.reshape_epochs()
        if epoch_by_movement:
            self.task_epochs = self._epoch_via_EMG()
        self.rereferenceType = refType
        print('end init')

    
    def replace_temp_ch_strings(self):
        """in mayo clinic data, had to replace some underscores with 'xxx' in MATLAB, so just fixing channel naming schema here."""
        for sigtype,sigs in self.data.items():
            for traj,channels in sigs.items():
                channels = {i.replace('xxx','_'):j for i,j in channels.items()}
                self.data[sigtype][traj] = channels
                
                
    
    def _audit_muscle_mapping(self) -> None:
        emg_channels = list(self.data['EMG']['EMG'].keys())
        audited_mapping = {}

        for movement, mapped_muscles in self.muscleMapping.items():
            matched_channels = []
            missing_muscles = []

            for muscle in mapped_muscles:
                muscle_match = self._match_emg_channel(muscle,emg_channels)
                if len(muscle_match) == 0:
                    missing_muscles.append(muscle)
                matched_channels.extend(muscle_match)

            audited_mapping[movement] = list(dict.fromkeys(matched_channels))

            if len(missing_muscles) > 0:
                print(f'No EMG channel match for {movement}: {missing_muscles}')

            if len(audited_mapping[movement]) == 0:
                raise ValueError(f'No EMG channels matched muscle mapping for {movement}: {mapped_muscles}')

        self.muscleMapping = audited_mapping
        print(f'audited muscle mapping: {self.muscleMapping}')

    def _match_emg_channel(self, muscle: str, emg_channels: list[str]) -> list[str]:
        muscle = str(muscle).strip()
        if muscle in emg_channels:
            return [muscle]

        muscle_lower = muscle.lower()
        muscle_norm = self._normalize_channel_match_text(muscle)
        return [
            channel for channel in emg_channels
            if muscle_lower in channel.lower() or muscle_norm in self._normalize_channel_match_text(channel)
        ]

    def _normalize_channel_match_text(self, value: str) -> str:
        return re.sub(r'[^a-z0-9]+','',value.lower())
    
    def plot_session_EMG_motor_onsets(self,save:bool=False):
        from collections import defaultdict
        epoch_info = self.epoch_info[0]
        motor_onset = self.motor_onset
        inputs = defaultdict(dict)
        reverse_mapping = {j[0]:i for i,j in self.muscleMapping.items()}
        for i,j in epoch_info.items():
            
            for key in self.muscleMapping[i]:
                motor_locs = np.asarray(motor_onset[i]) + np.asarray(j)
                inputs['move ON'].update({key:motor_locs[:,0]})
                inputs['move OFF'].update({key:motor_locs[:,1]})
                inputs['state ON'].update({key:np.array(j)[:,0]})
                inputs['state OFF'].update({key:np.array(j)[:,1]})
            
        
        
        fig = self.plot_session_EMG(inputs)
        fp = self.saveRoot/'figures'/'session-EMG-onsets'
        os.makedirs(fp,exist_ok=True)
        fig.savefig(fp/f'{self.sessionID}-EMG-Onsets.png')
        fig.savefig(fp/f'{self.sessionID}-EMG-Onsets.svg')
    
    def plot_session_EMG(self,additional_ROIs:Optional[Dict]=None)-> Figure:
        n = len(self.data['EMG']['EMG'])
        num=f'{self.subject}-Session-EMG'
        fig, ax = plt.subplots(n+1,1,sharex=True,num=num)
        
            
        for i,a in zip(self.data['EMG']['EMG'],np.ravel(ax)[0:-1]):
            data = self.data['EMG']['EMG'][i]
            t = np.linspace(0,len(data)/self.fs,len(data))
            a.plot(t,data,label='_')
            a.set_title(i)
        
            if additional_ROIs is not None:
                colors = iter(distinctipy.get_colors(len(additional_ROIs)))
                try:
                    if i not in additional_ROIs:
                        for label, vals in additional_ROIs.items():
                            locs = vals[i]
                            # a.scatter(t[locs],data[locs],label=f'{label}',c=next(colors))
                            c = next(colors)
                            for l in locs:
                                a.axvline(t[l],label=f'{label}',c=c)
                    else:
                        locs = additional_ROIs[i]
                        a.scatter(t[locs],data[locs],label='_')
                    handles, labels = plt.gca().get_legend_handles_labels()
                    by_label = dict(zip(labels, handles))
                    a.legend(by_label.values(), by_label.keys())
                except KeyError:
                    print('Key mapping incorrect, format should be label:dict where dict contains the muscle mapping event keys, or just directly the muscle mapping keys as the primary dict keys')
        
        self.plotStimuli(self.epoch_info[0],ax = ax[-1])
        fig.suptitle(num)
        return fig
    
    
    def save_movement_latencies(self,savepath:Path|None=None)->None:
        if savepath is None:
            savepath = self.aggregate_results_dir
        else:
            savepath = Path(savepath)
        df = pd.DataFrame(self.latencies)
        cols = list(df.columns)
        labs = [i.split('_')[-1] for i in cols]
        df.rename({i:j for i,j in zip(cols,labs)},axis=1,inplace=True)
        df_long = (df.stack().reset_index().rename(columns={'level_1': 'Movement', 0: 'Latency'}).drop(columns='level_0'))
        fp = savepath / f'{self.subject}_{self.sessionID}/{self.subject}_{self.sessionID}_movement-latencies.json'
        os.makedirs(savepath/f'{self.subject}_{self.sessionID}',exist_ok=True)
        df_long.to_json(fp)
    
    def plot_movement_latencies(self)->Figure:
        df = pd.DataFrame(self.latencies)
        cols = list(df.columns)
        labs = [i.split('_')[-1] for i in cols]
        df.rename({i:j for i,j in zip(cols,labs)},axis=1,inplace=True)
        df_long = (df.stack().reset_index().rename(columns={'level_1': 'Movement', 0: 'Latency'})
            .drop(columns='level_0'))
        fig,ax = plt.subplots(1,1)
        ax.spines[['right','top','bottom']].set_visible(False)
        ax.set_ylim(0,3000)
        sns.boxplot(data=df_long,x='Movement',y='Latency')
        
        
    
    
    def remove_trajectory(self,traj_labels:list[str]):
        if len(traj_labels) > 0:
            for traj in traj_labels:
                try:
                    self.data['sEEG'].pop(traj)
                except KeyError:
                    print(f'No Traj Named {traj}')
        
        
    def _processSignals(self,load=True,refType:str='common'):
        commonAvg = self.getCommonAverages()
        fname = f'{refType}_processed.pkl'
        if fname in os.listdir(self.subjectDir / 'preprocessed') and load==True:
            signalGroups = readPickle(self.subjectDir / 'preprocessed' /fname)
            print(f'loaded data from {fname}')
        else:
            signalGroups = {}
            for sig in self.signalTypes:
                signalGroups[sig] = self._segmentSignals(sig)
            for sigType,data in signalGroups.items():
                if sigType == 'EMG':
                    data = self.processEMG(data,plotWorkFlow=False)
                if sigType == 'sEEG':
                    data = self.process_sEEG(data,refType,commonAvg['sEEG'])
                if sigType == 'ECG':
                    data = self.processECG(data)
                if sigType == 'EEG':
                    data = self.processEEG(data)
                signalGroups[sigType] = data
            writePickle(signalGroups,self.subjectDir / 'preprocessed',fname=fname)
            print('preprocessed the data, saved under {}'.format(fname))
        return signalGroups
    def remove_references(self)-> tuple:
        data = {k:v for k,v in self.data['sEEG'].items() if k.find('REF')<0}
        ref = {k:v for k,v in self.data['sEEG'].items() if k.find('REF')>=0}
        return data, ref

    def probeSignalQuality(self,channel:str=''):
        allChans = list(self.data['sEEG'].keys())
        if channel == '':
            shank = allChans[0]
            data = list(self.data['sEEG'][shank].keys())
            channel = data[0]
        else:
            shank = channel.split('_')[0]
        data = self.data['sEEG'][shank][channel]
        f,pxx = sig.welch(x=data,fs=self.fs,window=sig.get_window('hann',Nx=self.fs),scaling='density')
        t = np.linspace(0,len(data)/self.fs,len(data))
        alpha = bandpass(data,self.fs,[8,13],4)
        beta = bandpass(data,self.fs,[14,28],4)
        high_gamma = bandpass(data,self.fs,self.gammaRange,4)
        fig, (ax1,ax3,ax4,ax5) = plt.subplots(4,1,sharex=True)
        ax1.plot(t,data)
        ax1.set_title(channel)
        # ax2.semilogy(f,pxx)
        # ax2.set_ylabel('(V**2/Hz)')
        # ax2.set_xlabel('Hz')
        # ax2.set_title(f'{channel} PSD')
        # ax2.set_xlim([1,300])
        ax3.plot(t,alpha)
        ax3.set_title('alpha')
        ax4.plot(t,beta)
        ax4.set_title('beta')
        ax5.plot(t,high_gamma)
        ax5.set_title('broadband gamma')
        plt.show()

    


    def getBroadBandGamma(self,gammaType:str=''):
        data = self.data.copy()
        if gammaType.lower() =='wide':
            bandSplit = ([70,80],[80,90],[90,100],[100,110],[110,120],[120,130],[130,140],[140,150],[150,160],[160,170])
        else:
            bandSplit = ([65,75],[75,85],[85,95],[95,105],[105,115])
        
        output = {}
        for traj,chans in data['sEEG'].items():
            traj_data = {}
            for channel,stream in chans.items():
                bands = np.empty([len(bandSplit),len(stream)])
                for i,band in enumerate(bandSplit):
                    p = bandpass(stream,self.fs,Wn=band,order=3)
                    pxx = hilbert_env(p) **2
                    bands[i] = pxx
                
                stream = sum(bands)
                # ax = plt.subplot(6,1,1)
                # ax.plot(temp)
                stream = np.log10(stream)
                # ax = plt.subplot(6,1,2)
                # ax.plot(temp)
                stream = zscore_normalize(stream)
                # ax = plt.subplot(6,1,3)
                # ax.plot(temp)
                stream = moving_average_np(stream,1000)
                # temp = savitzky_golay(temp,window_size=999,order=0)
                
                # ax = plt.subplot(6,1,4)
                # ax.plot(temp)
                stream = math.e**stream
                # ax = plt.subplot(6,1,5)
                # ax.plot(temp)
                stream = stream - 1
                # ax = plt.subplot(6,1,6)
                # ax.plot(temp)
                traj_data[channel] = stream 
            output[traj] = traj_data
        output = alphaSortDict(output)
        data['sEEG'] = output
        return data
    def processECG(self,ECG:dict)-> dict:
        output ={}
        output['ECG'] = ECG
        return output
    def processEMG(self,EMG:dict,plotWorkFlow=False)-> dict:
        muscles = set([i.split('_')[0] for i in EMG.keys()])
        hold = {}
        output = {}
        for muscle in muscles:
            data = [i for k,i in EMG.items() if k.find(muscle)>-1]
            emg = self._bipolarReference(data[0],data[1])
            bp = bandpass(emg,fs=self.fs,Wn=[25,400],order=3)
            n = notch(bp,self.fs,60,30,1)
            n = notch(n,self.fs,120,60,1)
            n = notch(n,self.fs,180,90,1)
            abs_n= np.abs(n)
            log10 = np.log10(abs_n)
            z = zscore_normalize(log10)
            # smoothz = savitzky_golay(z,window_size=int(self.fs/2)-1,order = 0)
            smoothz = moving_average_np(z,window_size=int(self.fs/2))
            temp = hilbert_env(abs_n,smooth=101)
            expon_z = math.e**smoothz
            hold[muscle] = expon_z - 1
            if plotWorkFlow:
                fig,(a00,a0,a1,a2,a3,a4,a5,a6)  = plt.subplots(8,1, sharex=True)
                a00.plot(data[0][55000:115000:2])
                a00.plot(data[1][55000:115000:2])
                a0.plot(emg[55000:115000:2])
                a1.plot(n[55000:115000:2])
                a1.set_ylabel('filt')
                a2.plot(abs_n[55000:115000:2])
                a2.set_ylabel('abs')
                a3.plot(log10[55000:115000:2])
                a3.set_ylabel('log10')
                a4.plot(z[55000:115000:2])
                a4.set_ylabel('z score')
                a5.plot(smoothz[55000:115000:2])
                a5.set_ylabel('smoothing')
                a6.plot(expon_z[55000:115000:2]-1)
                a6.set_ylabel('exponentiated')
                fig.suptitle
                plt.show()
            # hold[muscle] = temp
        output['EMG'] = hold
        return output
    def processEEG(self,EEG:dict)-> dict:
        output = {}
        output['EEG'] = EEG
        return output

    def _extract_sEEG_trajectories(self, channel_names) -> set[str]:
        trajectories = set()
        channel_bases = [channel.rsplit('_',1)[0] for channel in channel_names]
        stem_channel_numbers = defaultdict(list)
        numeric_trajectory_candidates = defaultdict(list)

        for base in channel_bases:
            match = re.match(r'^(.+?)(\d+)$',base)
            if match is None:
                trajectories.add(base)
                continue

            stem, channel_digits = match.groups()
            trajectories.add(stem)
            stem_channel_numbers[stem].append(int(channel_digits))

            if len(channel_digits) > 1:
                numeric_trajectory_candidates[f'{stem}{channel_digits[0]}'].append(channel_digits[1:])

        for candidate, channel_numbers in numeric_trajectory_candidates.items():
            candidate_stem = re.sub(r'\d+$','',candidate)
            stem_numbers = stem_channel_numbers[candidate_stem]
            min_channel_number = min(stem_numbers)

            if min_channel_number > 10 and len(channel_numbers) > 1:
                trajectories.add(candidate)
                trajectories.discard(candidate_stem)

        return trajectories

    def process_sEEG(self,sEEG:dict,rerefType: str,commonAvg)-> dict:
        import re

        trajectories = self._extract_sEEG_trajectories(sEEG.keys())
        trajectories= set(trajectories)
        printstr = ''.join([f'{i}\n' for i in trajectories])
        print(f'---------\ntrajectories extracted\n{printstr}\n--------')
        if 'RE' in trajectories:
            trajectories.remove('RE')
            trajectories.add('REF')
        
        output = {}
        def get_trajectory(name: str, trajectories: set[str]) -> str | None:
            base = name.rsplit("_", 1)[0]
            matches = [
                traj for traj in trajectories
                if base.startswith(traj) and base[len(traj):].isdigit()
            ]

            if not matches:
                return None

            return max(matches, key=len)

        for traj in trajectories:
            data = [v for k, v in sEEG.items() if get_trajectory(k,trajectories) == traj]
            labels = [k for k in sEEG.keys() if get_trajectory(k,trajectories) == traj]

            # data = [v for k,v in sEEG.items() if k[0:len(traj)]==traj and not k[len(traj)].isalpha()]
            # labels = [k for k,_ in sEEG.items() if k[0:len(traj)]==traj and not k[len(traj)].isalpha()]
            # labelSort = [int(re.findall(r"\d+",k.split('_')[0])[0]) for k in sEEG.keys() if k.find(traj)>-1]
            labelSort = labels.copy()
            labelSort.sort(key=natural_sort_key)
            indexVals = [labels.index(i) for i in labelSort]
            data = [data[i] for i in indexVals]
            labels = [labels[i] for i in indexVals]
                
            if rerefType.lower().find('bip')>-1:
                traj_data = {}
                for idx,vals in enumerate(data[0:-1]):
                    
                    e2 = labels[idx+1].split('_')[0].replace(traj,'')
                    e1 = labels[idx].split('_')[0].replace(traj,'')
                    e2Int = int(e2)
                    # e1int = int(re.findall(r"\d+",e1)[0])
                    e1int = int(e1)
                    if e1int + 1 == e2Int:
                        label = f'{traj}{e1int}-b-{e2Int}'
                        temp = self._bipolarReference(data[idx+1],vals)
                        # temp = notch(temp,self.fs,60,30,1)
                        traj_data[label] = temp
                    else:
                        pass 
                output[traj] = traj_data
            elif rerefType.lower().find('com')>-1:
                # data = [v for k,v in sEEG.items() if k.find(traj)>-1]
                traj_data = {}
                for idx,vals in enumerate(data):
                    # label = f'{traj}_{idx+1}'
                    label = f'{traj}{idx+1}'
                    temp = vals - commonAvg
                    # temp = notch(temp,self.fs,60,30,1)
                    traj_data[label] = temp 
                output[traj] = traj_data
            elif rerefType.lower().find('lapl')>-1:
                # data = [v for k,v in sEEG.items() if k.find(traj)>-1]
                # labels = [k for k,_ in sEEG.items() if k.find(traj)>-1]
                traj_data = {}
                for idx,vals in enumerate(data):
                    if idx == 0:
                        e2 = re.findall(r"\d+",labels[idx+1].split('_')[0])
                        e1 = labels[idx].split('_')[0]
                        e1int = int(re.findall(r"\d+",e1)[0])
                        if e1int + 1 == int(e2[0]):
                            label = f'{e1}-b-{e2[0]}'
                            temp = self._bipolarReference(data[idx+1],vals)
                        # temp = notch(temp,self.fs,60,30,1)
                            traj_data[label] = temp
                        else:
                            pass
                    elif idx == len(data)-1:
                        e2 = re.findall(r"\d+",labels[idx+1].split('_')[0])
                        e1 = labels[idx].split('_')[0]
                        e1int = int(re.findall(r"\d+",e1)[0])
                        if e1int + 1 == int(e2[0]):
                            label = f'{traj}{e1}-b-{e2[0]}'
                            temp = self._bipolarReference(vals,data[idx-1])
                        # temp = notch(temp,self.fs,60,30,1)
                            traj_data[label] = temp
                        else:
                            pass
                    else:
                        label = f'{labels[idx]}-laplace'
                        temp = self._laplacianRereference(vals,data[idx+1],data[idx-1])
                        # temp = notch(temp,self.fs,60,30,1)
                        traj_data[label] = temp
                output[traj] = traj_data 
            
            
            else:
                # data = [v for k,v in sEEG.items() if k.find(traj)>-1]
                traj_data = {}
                for idx,vals in enumerate(data):
                    label = labels[idx]
                    temp = vals
                    # temp = notch(temp,self.fs,60,30,1)
                    traj_data[label] = temp 
                output[traj] = traj_data
        output = alphaSortDict(output)
        return output
    
    def _epochERPs(self)-> dict:
        epochInfo = self.epoch_info
        epochs = {}
        offset_shift = int(1.5*self.fs)
        for i,j in zip(epochInfo[0],epochInfo[1]):
            m,r = epochInfo[0][i],epochInfo[1][j]
            epochs[i] = [[p[0],p[1]+offset_shift,q[1]] for p,q in zip(m,r)]
        epochs['info'] = ['motor onset', 'motor offset', 'rest offset']
        return epochs
    
    def run_ERP_processing(self,show=True,close=False,save=True,
                        gamma=True,mu=False,beta=False,plot=True, export=True)->None:
        if not plot:
            save = False
            show = False
            close = False
        epochs = {}
        for k,v in self.ERP_epochs.items(): # epoch information (muscle, list of intervals)
            if k.find('info') < 0:
                signals = {}
                for sigType, values in self.data.items(): # (type of signal, dictionary of all data)
                    trajectories = {}
                    for traj, chan in values.items(): # (name of specific trajectory, recording sites on the trajectory)
                        channel = {loc: [[data[on:end+1],[0,restOn-on+1,end-on+1]] for (on,restOn, end) in v] for loc, data in chan.items()} # dict comprehension to build epochs from intervals on each channel on a trajectory
                        if sigType in signals:
                            signals[sigType].update(channel) 
                        else:
                            signals[sigType] = channel
                epochs[k] = signals
        self.ERPS = {}
        if gamma:
            gammaERP = self.highGamma_ERP(epochs)
            if plot:
                gammaERP.plotAverages_per_trajectory(self.subject)
            self.ERPS['gamma'] = gammaERP

        if beta:
            betaERP = self.beta_ERP(epochs)
            if plot:
                betaERP.plotAverages_per_trajectory(self.subject)
            self.ERPS['beta'] = betaERP
        if mu:
            muERP = self.mu_ERP(epochs)
            if plot:
                muERP.plotAverages_per_trajectory(self.subject)
            self.ERPS['mu'] = muERP
        if save:
            outDir = self._validateDir(mainDir=self.aggregate_results_dir,subDir=f'{self.subject}_{self.sessionID}')
            outDir = self._validateDir(mainDir=outDir,subDir='ERPs')

            if export:
                for i,j in self.ERPS.items():
                    export_ERP_Obj(j,self.subject,outDir,method = f'{i}_ERP')
            outDir = self._validateDir(subDir='figures')
            outDir = self._validateDir(subDir='figures/ERP')
            for i in plt.get_figlabels():
                plt.figure(i)
                outDir = self._validateDir(subDir='figures/ERP/png')
                plt.savefig(outDir / f'{i}.png')
                outDir = self._validateDir(subDir='figures/ERP/svg')
                plt.savefig(outDir / f'{i}.svg')
        if close:
            plt.close('all')
            show = False
        if show:
            plt.show()
        return epochs
    
    def run_coactivation(self,save:bool=False, plot: bool=False):
        data: ERP_struct = self.ERPS['gamma']
        imageDir = self._validateDir(self.saveRoot,'figures/ERP/iso_svg')
        dataDir = self._validateDir(mainDir=self.aggregate_results_dir,subDir=f'{self.subject}_{self.sessionID}')
        data.emg_isolation(self.subject,self.muscleMapping,save=save,plot=plot,figPath = imageDir, dataPath =dataDir)
        return 0
             
    def highGamma_ERP(self,data,power: bool=True)-> ERP_struct:
        inputData = data
        output = self.general_ERP(inputData, self.gammaRange,power=power)
        return output
    def beta_ERP(self,data,power: bool=True)-> ERP_struct:
        inputData = data
        output = self.general_ERP(inputData, [14,30],power=power)
        return output
    def mu_ERP(self,data,power: bool=True)-> ERP_struct:
        inputData = data
        output = self.general_ERP(inputData, [12,15],power=power)
        return output
    def broadband_ERP(self,data,power: bool=False)-> ERP_struct:
        inputData = data
        output = self.general_ERP(inputData,power=power)
        return output
    def general_ERP(self,epochs,filterBand:list = [0.5,170],power:bool=False)->ERP_struct:
        """take epochs of data, overlay them per each channel and extract average ERPs
        ----------
        Parameters:
            epochs (dictionary): nested dict of signal types epoch
            filterBand (list, optional): lowcut and highcut for bandpass filtering. Defaults to [0.5,1000].
            power (bool, optional): true if power of the signal should be computed via the hilbert transform. Defaults to False.
        ----------
        Returns:
            ERP_struct: class with access to type, filterband, averages and raw data for an ERP,
            also 
        """
        aggregateData = {}
        for mv, data in epochs.items():
            averages = {}
            raw = {}
            stdevs = {}
            agg = data['sEEG']
            agg.update(data['EMG'])
            gen = ([channel,vals] for channel,vals in agg.items() if channel.find('REF')<0)
            for i in gen:
                channel = i[0]
                temp = []
                for epoch,info in i[1]:
                    if not any(char.isdigit() for char in channel):
                        "Parsing for EMG channels"
                        if channel[0:3] != 'EMG': 
                            channel = f'EMG_{channel}'       
                    elif power:
                        "Getting Timeseries Power"
                        # if filterBand[1] - filterBand[0] > 10:
                        #     filtBands = [[filterBand[0]+10*i,filterBand[0]+10*(i+1)] for i in range(int((filterBand[1]-filterBand[0])/10)-1)]
                        # else:
                        #     filtBands = [filterBand]
                        # hold = []
                        # for b in filtBands:
                        #     d = bandpass(epoch,self.fs,b,order=4)
                        #     hold.append(hilbert_env(d)**2)
                        # epoch = sum(hold)
                        raw_trace = epoch
                        bp = bandpass(epoch,self.fs,filterBand,order=4)
                        hilb = hilbert_env(bp,smooth=0)**2
                        zhilb = zscore_normalize(hilb)
                        epoch = moving_average_np(zhilb,1000)
                        # epoch_s = savitzky_golay(epoch,201,1)
                        # if channel.find('KL') > -1:
                        #     fig = plt.figure('ERP methods')
                        #     ax = fig.add_subplot(6,1,1)
                        #     t = np.linspace(-.5,len(epoch)/self.fs,len(bp))
                        #     ax.plot(t,raw_trace)
                        #     ax = fig.add_subplot(6,1,2)
                        #     ax.plot(t,bp)
                        #     ax = fig.add_subplot(6,1,3)
                        #     t = np.linspace(-.5,len(epoch)/self.fs,len(hilb))
                        #     ax.plot(t,hilb)
                        #     ax = fig.add_subplot(6,1,4)
                        #     t = np.linspace(-.5,len(epoch)/self.fs,len(zhilb))
                        #     ax.plot(t,zhilb)
                        #     ax = fig.add_subplot(6,1,5)
                        #     t = np.linspace(-.5,len(epoch)/self.fs,len(epoch))
                        #     ax.plot(t,epoch)
                        #     ax = fig.add_subplot(6,1,6)
                        #     t = np.linspace(-.5,len(epoch_s)/self.fs,len(epoch_s))
                        #     ax.plot(t,epoch_s)
                            
                        #     fig.suptitle(channel)
                        #     plt.show()
                    else:
                        "Just looking at voltage"
                        epoch = bandpass(epoch,self.fs,filterBand,order=4)        
                    temp.append(epoch)
                averages[channel]=np.average(temp,axis=0)
                stdevs[channel] = np.std(temp,axis=0)
                raw[channel] = temp
            aggregateData[mv] = [averages,stdevs,raw]
        output = ERP_struct(aggregateData,filterBand,power,self.fs)
        return output
        
    def _segmentSignals(self,sigType:dict):
        out = {}
        for k,i in self.channels.items():
            if i == sigType:
                out[k] = self.data[k]
        return out
    def _bipolarReference(self,a,b):
        return b-a  
    
    def _laplacianRereference(self,data:np.ndarray,upstream:np.ndarray,downstream:np.ndarray):
        x=data - np.mean((upstream,downstream),axis=0)
        return x
    def export_epochs(self,signalType,fname):
        out = {}
        for i in list(self.muscleMapping.keys()):
            move = self.task_epochs.query("type==@signalType & movement==@i")
            numCols = [i for i in move.columns if type(i)==int]
            for row in move.iterrows():
                temp = row[1][numCols].to_numpy()
                # temp.insert(0, row[1]['movement'])
                out[row[1]['name']] = temp
            dir = self.saveRoot
            scio.savemat(dir/f'{fname}_{i}.mat',out)
        return 0
    def export_session_EMG(self):
        dat = self.data['EMG']['EMG']
        scio.savemat(self.saveRoot/'fullEMG.mat',dat)

    def reshape_epochs(self):
        move = pd.DataFrame()
        for k,d in self.task_epochs.items():
            move = pd.concat([move,self.epochs_to_df(d,k)])
        typeCol = ['move' for _ in range(move.shape[0])]
        move['class'] = typeCol
        rest = pd.DataFrame()
        for k,d in self.rest_epochs.items():
            rest = pd.concat([rest,self.epochs_to_df(d,k)])
        typeCol = ['rest' for _ in range(rest.shape[0])]
        rest['class'] = typeCol
        return move,rest
        
    def epochs_to_df(self,target:dict,ID:str):
        """used for reformatting epoch dicts into dataframes where columns are each epoch and rows are each channel
            the first column of the df will be a description of channel types for easier parsing
            ----------
            Params
            ----------
            target: dict
                nested dictionary structure containing epoch data for one movement type
                will work on rest and movement datastructures
            ID: str
                name of movement condition being fed in. 
            """
        remap = {}
        for k,i in target.items():
            temp = {}
            for j in i.values():
                temp.update(j)
            remap[k] = temp
        big_guy = []
        for c_type,v in remap.items():
            for a,b in v.items():
                    temp = [a,c_type,ID]
                    temp.extend(b)
                    big_guy.append(temp)
        num_epochs = len(big_guy[0]) - 3
        headers = [i+1 for i in range(num_epochs)];headers.insert(0,'movement'),headers.insert(0,'type');headers.insert(0,'name')
        return pd.DataFrame(big_guy,columns=headers)
        
    def _epochData(self,cond:str):
        if cond == 'move':
            idx = 0
        if cond == 'rest':
            idx = 1
        epochs = {}
        for muscle, intervals in self.epoch_info[idx].items(): # epoch information (muscle, list of intervals)
            signals = {}
            for sigType, values in self.data.items(): # (type of signal, dictionary of all data)
                trajectories = {}
                for traj, chan in values.items(): # (name of specific trajectory, recording sites on the trajectory)
                    channel = {loc: [data[on:end+1] for (on, end) in intervals] for loc, data in chan.items()} # dict comprehension to build epochs from intervals on each channel on a trajectory
                    trajectories[traj] = channel
                signals[sigType] = trajectories  
            epochs[muscle] = signals
        return epochs
    def _verifyEpochValidity(self):
        """prune epochs with incorrect lengths, usually resultant from splicing runs together."""
        from statistics import mode
        temp = list(self.epoch_info)
        for key in temp[0]:
            i = np.array(self.epoch_info[0][key])
            j = np.array(self.epoch_info[1][key])
            if len(i) != len(j): raise ValueError(f"different number of task ({len(i)}) and rest ({len(j)}) epochs in {key}")
            else:
                diffs = np.diff(i).ravel()
                ref_val = mode(diffs)
                i_mask = diffs != ref_val
                
                diffs = np.diff(j).ravel()
                ref_val = mode(diffs)
                j_mask = diffs != ref_val
                
                mask = i_mask + j_mask
                if any(mask):
                    i = np.delete(i,mask,axis=0)
                    j = np.delete(j,mask,axis=0)
                temp[0][key]=i
                temp[1][key]=j
                    
                    
                    
        self.epoch_info = tuple(temp)

    def _locateMuscleOnset(self,emg_stream,testplot=True)-> list:
        testplot=True
        invert = len(np.where(emg_stream > np.mean(emg_stream))[0]) > len(np.where(emg_stream < np.mean(emg_stream))[0])
        if invert: emg_stream = -emg_stream
        emg_stream = emg_stream - np.min(emg_stream)
        thresh = 0.5 *np.std(emg_stream) + np.mean(emg_stream)
        
        # peaks_cwt = sig.find_peaks_cwt(emg_stream, widths = int(0.25*self.fs), noise_perc=thresh)
        # peaks = [i for i in peaks_cwt if emg_stream[i] > thresh]
        # peak_thresh = .08*emg_stream[peaks[0]]
        # onset_peaks = peaks[0]
        # while onset_peaks > 0 and emg_stream[onset_peaks] > peak_thresh:
        #     onset_peaks -= 1
        
        
        xx = savitzky_golay(np.diff(emg_stream),int(self.fs*.1)+1,1)
        xx = (xx - np.mean(xx)) / np.std(xx)
        deriv_thresh = np.mean(xx) + 0.5
        locs = np.where(xx > deriv_thresh)[0]
        onset_deriv = np.min(locs)
        
        
        fig = plt.figure()
        plt.plot(emg_stream)
        plt.plot(xx)
        plt.scatter(locs,xx[locs],c='g',s=100)
        plt.close(fig)
        start = onset_deriv+1 # start epoching based on movement onset detected by smoothed, z-scores signal derivative > 0.5 (half a stdev, as zscore is stdev jitter in the signal)
        if start < 0:
            start = 0
        stop = int((3 * self.fs) + start) # step to 3s after movement onset, thus total signal length remains 3s.
        
        if testplot:
            fig = plt.figure()
            ax = plt.subplot(1,1,1)
            ax.plot(emg_stream, label='data')            
            ax.plot(xx,label='deriv')
            ax.axhline(deriv_thresh)

            ax.axhline(thresh, label='thresh',c=(0,0,0))
            ax.axvline(onset_deriv, c=(1,0.5,0),label="deriv_onset")
            ax.axvline(start, c=(0,1,1),label="start-signal")
            # ax.axvline(onset_peaks, c=(0,1,0),label="onset")
            # ax.axvline(onset_peaks-1000, c=(0,0,1),alpha=0.6)
            # ax.axvline(onset_peaks+4.5*self.fs,c=(0,0,1))
            # ax.axvline(onset_peaks-1000+4.5*self.fs,c=(0,0,1),alpha=0.6)
            # for peak in peaks:
            #     ax.axvline(peak, c=(1,0,0),label='_')

                
            ax.legend()
            plt.close()
        return [start,stop],onset_deriv
    
    def _epoch_via_EMG(self)->pd.DataFrame:
        if type(self.task_epochs) != pd.DataFrame:
            self.task_epochs, self.rest_epochs = self.reshape_epochs()
        output = pd.DataFrame()
        for m, ints in self.motor_onset.items():
            df = self.task_epochs.query("movement==@m")
            strKeys = df.columns.to_list()
            strKeys = [i for i in strKeys if type(i)==str]
            temp = df[strKeys].copy()
            for i,j in enumerate(ints):
                temp[i+1] = df[i+1].apply(lambda x:sliceArray(x,j)) 
            
            output = pd.concat([output,temp])
            del temp
        return output
        

    def _EMG_activity_epochs(self,testplots=False) -> tuple:
        output = {}
        latencies = {}
        for m_type, data in self.task_epochs.items():
            if m_type.find('rest') <0:
                epochOnsets = []
                epochLatencies = []
                epochIdx = []
                emg = {x:data['EMG']['EMG'][x] for x in self.muscleMapping[m_type]}
                keys = list(emg.keys())
                numEpochs = len(emg[keys[0]])
                plot_dat = []
                for i in range(numEpochs):
                    onset = [1e10, 0]
                    for muscle in self.muscleMapping[m_type]:
                        dat = emg[muscle][i]
                        plot_dat.append(dat)
                        temp, motorOnset = self._locateMuscleOnset(dat,testplots)
                        if temp[0] < onset[0]:
                            onset = temp
                    epochOnsets.append(onset)
                    epochIdx.append(motorOnset)
                    epochLatencies.append(motorOnset/self.fs * 1000)
                output[m_type] = epochOnsets
                latencies[m_type] = epochLatencies
                # self._EMG_onset_figure(plot_dat,epochIdx)
        return output,latencies

    def _EMG_onset_figure(self,data,onsets):
        fig = plt.figure()
        ax = fig.gca()
        data = np.abs(np.array(data))
        data = data - np.mean(data,axis=0)
        jitter = 0.05
        for idx,(i,j) in enumerate(zip(data,onsets)):
            ax.plot(i+jitter*idx)
            ax.scatter(j,i[j]+jitter*idx)
        
        pass

    def _validateDir(self,mainDir = '',subDir=''):
        if mainDir == '':
            if subDir != '':
                saveDir = self.saveRoot/subDir
            else:
                saveDir=self.saveRoot
        else:
            if subDir != '':
                saveDir = mainDir/subDir
            else:
                saveDir=mainDir
        os.makedirs(saveDir,exist_ok=True)
        print(f'{saveDir} as save path')
        return Path(saveDir)
    def _sEEG_epochPSDs(self,freqs):
        move = pd.DataFrame()
        cols = self.task_epochs.columns
        Nx = int(self.fs)
        window = sig.get_window('hann',Nx=Nx)
        f = np.linspace(freqs[0],freqs[1],int((freqs[1]-freqs[0])/(self.fs/Nx)),dtype=int)
        for col in cols :
            if type(col)==int:
                move[col] = self.task_epochs[col].apply(lambda x:single_channel_pwelch(x,self.fs,window,f_bound=freqs))
            else:
                move[col] = self.task_epochs[col]
        rest = pd.DataFrame()
        cols = self.task_epochs.columns
        for col in cols :
            if type(col)==int:
                rest[col] = self.rest_epochs[col].apply(lambda x:single_channel_pwelch(x,self.fs,window,f_bound=freqs))
            else:
                rest[col] = self.rest_epochs[col]
        return move,rest,f    
    def _epoch_PSD_average(self,df):
        out = pd.DataFrame()
        movements = list(self.muscleMapping.keys())
        for m in movements:
            d = df.query('movement == @m & type == "sEEG"').copy()
            numCols = [col for col in d if type(col) == int]

            avgs = d[numCols].apply(lambda x: (np.array(np.mean(x.to_numpy(),axis=0))),axis=1)
            std = d[numCols].apply(lambda x: (np.array(np.var(x.to_numpy(),axis=0))),axis=1)
            d['avg'] = avgs
            d['std'] = std
            out = pd.concat([out,d],ignore_index=True)
        targetKeys = [i for i in out.columns if type(i)==str]
        return out[targetKeys], out
    def _epoch_PSD_std(self,move,rest):
        strCols = ['name','type','movement']
        out = pd.DataFrame()
        res = pd.DataFrame()
        res['ms'] = move['std']
        res['rs'] = rest['std']
        res = res.apply(lambda x: (np.mean(x.to_numpy())),axis=1)
        out[strCols] = move[strCols]
        out['avg_std'] = res # note this avg std is across both movement and rest trials, and is currently computed element wise across the frequency band
        return out

    def _globalPSD_normalize(self, channel_norm:bool=True):
        """
        normalize brain recroding PSDs across entire session
        ----------
        Parameters
        ----------
        channel_norm: bool, default is True
            if True, return a dict of each normalized channel
            if False, return an dict of each channel filled with the average PSD of all channels    
        """
        # # numCols = [col for col in df2 if type(col) == int]
        # # sub_df2 = df2[numCols].copy()
        # # new_numCols = [col+10 for col in sub_df2]
        # aggregate = pd.DataFrame()
        # aggregate['av1'] = df1['avg']
        # aggregate['av2'] = df2['avg']
        # av1 = aggregate['av1'].mean()
        # av2 = aggregate['av2'].mean()
        # out = np.mean([av1,av2],axis=0)
        # # aggregate[new_numCols] = sub_df2[numCols]
        data = {}
        for i in self.data['sEEG'].values():
            data.update(i)
        
        window = window = sig.get_window('hann',Nx=self.fs)
        keys = []
        psds = []
        for k,v in data.items():
            pxx = single_channel_pwelch(v,self.fs,window)
            psds.append(pxx)
            keys.append(k)
        if channel_norm:
            out = {k:v for k,v in zip(keys,psds)}    
        else:
            avg = np.average(psds,axis=0)
            out = {k:avg for k in keys}
        return out
    
    def normalizePSDs(self,data,avgs)->pd.DataFrame:
        out = data.copy()
        out['global'] = data.loc[:]['name'].map(avgs)
        out['normalized'] = data.loc[:]['avg'] / out.loc[:]['global']
        return out
    def sliceDataFrame(self,df,slice,key)->pd.DataFrame:
        df[key] = df[key].apply(lambda x: sliceArray(x,slice))
        return df
    
    def somatotopic_tuning(self,result: dict,tuning_colors:np.ndarray,plotCMAP=False)-> dict:
        from src.functions.graphics import circle_gradient_key, somatotopic_resultant
        cmapResolution = len(tuning_colors)/360
        result = self.reshapeEffect(result)
        output = {}
        color_out = {}
        angle_key = {}
        targets = ['Hand','Foot','Tongue'] 
        t_angles = [complex_angle(np.exp(1j*np.pi/6)), complex_angle(np.exp(1j*np.pi*3/2)),complex_angle(np.exp(1j*np.pi*5/6))]
        t_colors = [tuning_colors[int(cmapResolution*complex_angle(np.exp(1j*np.pi/6)))],tuning_colors[int(cmapResolution*complex_angle(np.exp(1j*np.pi*3/2)))],tuning_colors[int(cmapResolution*complex_angle(np.exp(1j*np.pi*5/6)))]]#~270 deg
        angle_key = {targets[i]:{'angle':t_angles[i],'color':t_colors[i]} for i in range(len(targets))}
        if plotCMAP:
            circle_gradient_key(tuning_colors,target_names=targets,target_colors=t_colors)
            plt.show(block=False)
        for key,data in result.items():
            temp = {}
            res = somatotopic_resultant(data['Hand'], data['Foot'], data['Tongue'])
            mag = abs(res)
            theta = complex_angle(res)
            temp['mag'] = mag
            temp['theta'] = theta
            temp['complex'] = res
            temp['color'] = tuning_colors[int(theta*cmapResolution)]
            color_out[key] = tuning_colors[int(theta*cmapResolution)]
            output[key] = temp
        df = pd.DataFrame(output).T
        df.reset_index(inplace=True)
        df.rename({'index':'channel'},axis=1,inplace=True)
        
        return df, color_out, angle_key, tuning_colors
    
    def shared_representation(self,result: dict, sigchans:list)->pd.DataFrame:
        import math
        result = self.reshapeEffect(result)
        res = []
        for key,data in result.items():
            sr = math.cbrt(data['Hand']*data['Foot']*data['Tongue'])
            if key in sigchans:
                res.append([sr,True])
            else:
                res.append([sr,False])
        df = pd.DataFrame(res,index=list(result.keys()),columns=['Shared Rep','Significant'])
        df.reset_index(inplace=True); print(df)
        df.rename({'index':'channel'},axis=1,inplace=True)
        
        return df
    def task_power_analysis(self, save:bool=False,freqRange:list = [1,300],makePlots:bool=False)-> tuple:
        # from .functions.filters import moving_average_np
        motor, rest, f = self._sEEG_epochPSDs([freqRange[0],freqRange[1]+1])
        gamma_slice = [np.where(f==self.gammaRange[0])[0][0],np.where(f==self.gammaRange[-1])[0][0]+1]
        motor, fullMotor = self._epoch_PSD_average(motor)
        rest, fullRest = self._epoch_PSD_average(rest)
        g_av = self._globalPSD_normalize()
        fullMotor = self.__normalize_single_trial_PSDs(fullMotor,g_av)
        fullRest  = self.__normalize_single_trial_PSDs(fullRest,g_av)
        motor = self.normalizePSDs(motor,g_av)
        motor['norm_std']=fullMotor['norm_std']
        rest = self.normalizePSDs(rest,g_av)
        rest['norm_std']=fullRest['norm_std']
        motor_gamma = self.sliceDataFrame(motor,gamma_slice,key='normalized')
        rest_gamma = self.sliceDataFrame(rest,gamma_slice,key='normalized')
        stdev = self._epoch_PSD_std(motor,rest)
        stdev_gamma = self.sliceDataFrame(stdev,gamma_slice,key='avg_std')
        motor_gamma = motor_gamma.set_index('name')
        rest_gamma = rest_gamma.set_index('name')
        if makePlots: #generates plots, closes if saved, if not left open. Only leave open for single subject analysis
            gamma_f = sliceArray(f,gamma_slice)
            for movement in set(motor_gamma['movement']):
                for traj,chans in self.data['sEEG'].items():
                    num_chan = len(chans)
                    if num_chan > 0:
                        num_sqr =int(np.ceil(np.sqrt(num_chan)))
                        fig, axs = plt.subplots(num_sqr,num_sqr,sharex=True,sharey=True,figsize=(20,15),squeeze=False)
                        ax_counter = axs.ravel()
                        for idx,i in enumerate(chans):
                            ax1 = ax_counter[idx]
                            ax1.set_xlabel('frequency (Hz)')
                            ax2=ax1.twinx()
                            m_row = motor_gamma.loc[motor_gamma['movement'] == movement].loc[i]
                            r_row = rest_gamma.loc[rest_gamma['movement'] == movement].loc[i]
                            ax1.plot(f,10*np.log(m_row['avg']),label="move",c=(.8,0,.5))
                            ax1.plot(f,10*np.log(r_row['avg']) ,label="rest",c=(0.6,0.6,0.6))
                            ax1.set_ylabel('Power Spectrum Density (uV**2/Hz)')
                            ax2.plot(gamma_f,m_row['normalized'],label="_",c=(.8,0,.5))
                            ax2.plot(gamma_f,r_row['normalized'],label="_",c=(0.6,0.6,0.6))
                            ax2.set_ylim([-1,10])
                            ax2.set_ylabel('normalized power (a.u.)')
                            ax1.legend()
                            ax1.set_title(i)
                        fig.suptitle(f'{traj}, {movement} power spectra')
                        for a in axs.flat:
                            a.label_outer()
                        dirOut = self.saveRoot/'figures'/'power'
                        os.makedirs(dirOut,exist_ok=True)
                        fname = f'{traj}_{movement}_power_spectrum.png'
                        if save:
                            fig.savefig(dirOut/fname,transparent=True,)
                            plt.close() 
        motor_gamma = motor_gamma.reset_index()
        rest_gamma = rest_gamma.reset_index()
        r_sq = self.compute_cross_correlations(motor_gamma,rest_gamma,stdev_gamma)
        p, U_res, d_res,roc_res = self.compute_power_distribution_significance(fullMotor,fullRest,gamma_slice)
        # r_sq_all = self.compute_cross_correlations_by_trial(motor_gamma,rest_gamma,g_av)
        if save:
            saveDir = self._validateDir(mainDir=self.aggregate_results_dir,subDir=f'{self.subject}_{self.sessionID}')
            r_sq_out = {i.split('_')[-1]:j for i,j in r_sq.items()}
            df = pd.DataFrame(r_sq_out)
            df.reset_index(inplace=True)
            df.rename({'index':'channel'},inplace=True,axis=1)
            df.set_index('channel',inplace=True)
            scio.savemat(saveDir/f'{self.sessionID}_rsq.mat',r_sq_out)
            df.to_csv(saveDir/f'{self.subject}_{self.sessionID}_rsq.csv')
        return r_sq, p, U_res, d_res,roc_res
    
    def export_task_power(self,label:str,metric: dict,p: dict,savepath:Path,thresh=0.1)->None:
        """Exports Json file of task effect measure and significance value (ranksum) to an aggregate data dir passed to this function"""
        os.makedirs(savepath,exist_ok=True)
        _, response_class, _ = self.parse_results_for_triple_responders(metric,thresh=thresh)
        label = label.replace('_','-')
        df = pd.DataFrame.from_dict(metric)
        df.rename({i:f'{i}_{label}' for i in df.columns},axis=1,inplace=True)
        df_p = pd.DataFrame.from_dict(p)
        df_p.rename({i:f'{i}_p' for i in df_p.columns},axis=1,inplace=True)
        df = df.join(df_p)
        df['class'] = response_class
        json_out = df.to_json()
        with open(savepath/f'{label}_{self.subject}_metrics.json','w') as fp:
            json.dump(json_out,fp)
        
        
    def __normalize_single_trial_PSDs(self,data_df:pd.DataFrame,global_average: dict):
        cols = np.linspace(1,10,10,dtype=int).tolist()
        renameCols = [f'norm_{i}' for i in cols]
        temp = pd.DataFrame()
        # t1 = pd.DataFrame()
        for k,v in global_average.items():
            temp1:pd.DataFrame = data_df.loc[data_df['name'] == k]
            t1 = temp1.copy()
            t1[cols] = temp1.loc[:,cols].map(lambda x: divide_by_array(x,v))
            temp = pd.concat([temp,t1])
        temp.rename({i:j for i,j in zip(cols,renameCols)},axis=1,inplace=True)
        temp.sort_index(axis=0,inplace=True)
        data_df[renameCols] = temp[renameCols]
        data_df['norm_std'] = data_df.apply(lambda x: np.std(np.column_stack(x[renameCols].to_numpy()),axis=1),axis=1)
        return data_df
    
    
    
    
    def compute_cross_correlations(self,motor:pd.DataFrame,rest:pd.DataFrame,stdev:pd.DataFrame):
        res = {}
        channels = motor['name'].to_list()
        motor.set_index('name',inplace=True)
        rest.set_index('name',inplace=True)
        stdev.set_index('name',inplace=True)
        for i in self.muscleMapping.keys():
            m_m = motor.query('movement==@i')
            r_m = rest.query('movement==@i')
            s_m = stdev.query('movement==@i')
            temp = {}
            for chan in channels:
                m = m_m.loc[chan,'normalized']
                r = r_m.loc[chan,'normalized']
                s = s_m.loc[chan,'avg_std']
                r_sq = signed_cross_correlation(m,r)
                temp[chan] = r_sq
            out = {i:temp[i] for i in temp.keys() if i.find('REF')<0}
            res[i] = out
        
        return res
    

    def compute_power_distribution_significance(self,motor:pd.DataFrame,rest:pd.DataFrame,frequency_slice:list):
        U_res = {}
        d_res = {}
        roc_res = {}
        p_res = {}
        r_sq = {}
        channels = motor['name'].to_list()
        motor.set_index('name',inplace=True)
        rest.set_index('name',inplace=True)
        # epochCols = [i for i in motor.columns if type(i)==int]
        cols = np.linspace(1,10,10,dtype=int).tolist()
        epochCols = [f'norm_{i}' for i in cols] # get normalized channel values to account for 1/f scaling. 
        for i in self.muscleMapping.keys():
            m_m = motor.query('movement==@i')
            r_m = rest.query('movement==@i')
            temp ={}
            d_temp = {}
            roc_temp = {}
            p_temp = {}
            rsq_temp = {}
            for chan in channels:
                if chan.find('REF')<0:
                    m = m_m.loc[chan,epochCols].to_numpy()
                    m_avg = epoch_powerAverage(m,frequency_slice)
                    r = r_m.loc[chan,epochCols].to_numpy()
                    r_avg = epoch_powerAverage(r,frequency_slice)
                    U,p = mannwhitneyU(m_avg,r_avg)
                    d = cohendsD(m_avg,r_avg)
                    roc = calc_ROC(m_avg,r_avg,plot=False)
                    # rsq_temp[chan] = signed_cross_correlation(m_avg)
                    if chan == 'KL_10':
                        pass
                    d_temp[chan] = d
                    temp[chan] = U
                    roc_temp[chan] = roc
                    p_temp[chan] = p
            U_res[i] = temp
            d_res[i] = d_temp
            roc_res[i] = roc_temp
            p_res[i] = p_temp
        return p_res, U_res, d_res,roc_res
    def returnSignificantChannels_perTask(self,data,alpha=0.05,saveTXT=False):
        res = {}
        for cond, items in data.items():
            temp = []
            for c, p in items.items():
                if p < alpha:
                    temp.append(c)
            res[cond] = temp
        targetTrajs = 'IJKLM'
        if saveTXT:
            saveDir = self._validateDir(subDir='metrics')
            with open(saveDir/'sig_chans.txt', 'w') as fp:
                for cond in res:
                    count = 0
                    fp.write(f'\n{cond}\n')
                    for i in res[cond]:
                        fp.write(f'{i},')
                        if targetTrajs.find(i[0].upper()) >-1:
                            count +=1
                    print(f'{cond} num target chans: {count}')
        return res
    
    def returnSignificantLocations(self,pvalDict,alpha):
        data = self.reshapeEffect(pvalDict)
        sig = []
        no_sig = []
        description = {}
        for channel, vals in data.items():
            ps = list(vals.values())
            ps = np.array(ps)
            if np.any(ps < alpha):
                sig.append(channel)
                description[channel] = 1
            else:
                no_sig.append(channel)
                description[channel] = 0
        return sig, no_sig, description
            

    def aggregateResults(self,r_sq, p, U_res, d_res,roc_res,saveMAT=False):
        sigDict = self.returnSignificantChannels_perTask(p,alpha = 0.05)
        sig_r = {}
        sig_d = {}
        sig_roc = {}
        sig_U = {}
        for cond, chans in sigDict.items():
            sig_r   [cond]= parseDictViaKeys(   r_sq[cond], keys=chans)
            sig_d   [cond]= parseDictViaKeys(  d_res[cond], keys=chans)
            sig_roc [cond]= parseDictViaKeys(roc_res[cond], keys=chans)
            sig_U   [cond]= parseDictViaKeys(  U_res[cond], keys=chans)
        outs = [sig_r,sig_d,sig_roc,sig_U,p]
        lab = ['rsq','cohen','roc','U','pval']
        if saveMAT:
            for i,l in zip(outs,lab):
                self.dict2mat(i,name=f'{l}_sig')
        return sig_r,sig_d,sig_roc,sig_U
    
    def visualizeMetrics(self,sig_r,sig_d,sig_roc,sig_U,numBins=10):
        labels = ['task','chan','metric','value']
        temp = []
        out = pd.DataFrame()
        tasks = list(sig_r.keys())
        for i,task in enumerate(tasks):
            
            for k in sig_r[task].keys():
                cohenNorm = max(list(sig_d[task].values()))
                temp.append([task,k,'R_squared',(sig_r[task][k]+1)/2])
                temp.append([task,k,"Cohen's d",((sig_d[task][k]/cohenNorm)+1)/2])
                # temp.append([task,k,'rsq',sig_r[task][k]])
                # temp.append([task,k,'cohen',sig_d[task][k]])
                temp.append([task,k,'AUC',sig_roc[task][k]])
                # temp.append([task,k,'U',sig_U[task][k]/100])
            # fig = plt.figure(num=f'{self.session} {task}_count')
            # ax = plt.gca()
            df = pd.DataFrame(temp,columns=labels)
            # df.sort_values('value',inplace=True)
            df.sort_values('metric',inplace=True)
            # sns.stripplot(df,x='metric',y='value',ax=ax)
            # ax.set_title('Metrics')
            # ax.tick_params(labelrotation=90)

            fig = plt.figure(num=f'{self.sessionID} {task}_hist')
            ax = plt.gca()
            lab = task.split('_')
            lab2 = self.sessionID.split('_')
            sns.histplot(df,x='value',hue='metric',ax=ax,stat='percent',kde=True,bins=numBins)
            ax.set_title(f'{lab[-1]}, {lab2} ')
            ax.axvline(0.5,label='Increase Boundary',c=(0,0,0),linestyle='--')
            out = pd.concat([out,df],ignore_index=True)
        # for a in ax.flat:
        #     a.label_outer()
        return out
    def show(self):
        plt.show()

    def dict2mat(self,dic,name='', saveFolder='significance'):
        saveDir = self._validateDir(saveFolder)
        for entry,values in dic.items():
            scio.savemat(saveDir/f'{name}_{entry}.mat',values)

    def cluster_optimization(self,metric,effectLabel,dataSubset:list=[],show: bool=False,save:bool=False,close:bool=True):
        import random
        data = self.reshapeEffect(metric)
        label = f'{self.subject}_{effectLabel}'
        if len(dataSubset) > 0:
            # print('parsing via keys')
            data = parseDictViaKeys(data=data,keys=dataSubset)
            tag = 'significant'
        else:
            tag = 'all'
        colors = distinctipy.get_colors(6,rng=random.seed(0),pastel_factor=0)
        n_samp = len(data)
        num_clusters = range(2,n_samp)
        clusters = []
        for j in num_clusters:
            classifier,xyz = self.kmeans_cluster(data,j,True)
            labels=classifier.fit_predict(xyz)
            silhouette_score = metrics.silhouette_score(xyz,labels)
            silhouette_score_samples = metrics.silhouette_samples(xyz,labels)
            clusters.append({'num':j,'score':silhouette_score,'score_samples':silhouette_score_samples,'clf':classifier})
            # print(i)
        fig = plt.figure(figsize=(20,20),num='cluster optimization')
        row = 1; col =1
        ax = fig.add_subplot(row, col, 1, projection='3d')
        ax.view_init(elev=15, azim=200, roll=0)
        ax.grid(False)
        ax.set_axis_off()
        thresh = np.max(abs(xyz.flatten()),axis=-1)
        scaling = 15
        xLine = np.linspace(2,thresh*(scaling-5),10)
        axLine = np.linspace(0,thresh*1.2,10)
        offAx = np.linspace(0,0,10)
        max_clusters = 5
        spacing = np.linspace(2,thresh*(scaling-5),max_clusters)
        ax.plot(xs=xLine,ys=offAx, zs=offAx, c=(0,0,0))
        for i in range(5):
            res = clusters[i]
            offset = spacing[i]
            centers = res['clf'].cluster_centers_
            labels = res['clf'].labels_
            labelIds = set(labels)
            distances = {}
            cmap = [colors[j] for j in res['clf'].labels_]
            for j,c in zip(labelIds,centers):
                targetLabels = np.where(labels == j, labels,-1)
                distances[j] = [euclidean_distance(c,q) for q,p in zip(xyz,targetLabels) if p > -1]
                if len(distances[j]) > 1:
                    kernel = stats.gaussian_kde(distances[j])
                    kernel_x = np.linspace(min(distances[j]),max(distances[j]),1000)
                    density = kernel(kernel_x)
                # density = density/np.trapz(density,x=kernel_x)
                    y = np.linspace(0,0,1000)
                # ax.plot(xs=kernel_x+c[0]+offset,zs=y-.2,ys=-.3*density,color=colors[i])
                    filled = plt.fill_between(kernel_x + offset+c[0]*.5,-.3*density, 0, color=colors[j], alpha=0.1)
                    ax.add_collection3d(filled, zs=-.2, zdir='z')
                    ax.scatter(xs=c[0]+offset,ys=c[1],zs=c[2],color=adjust_color((0,0,0),0.7),marker='*',s=100,alpha=1)
                else:
                    ax.scatter(xs=c[0]+offset,ys=c[1],zs=c[2],color=adjust_color(colors[j],0.7),marker='*',s=100,alpha=1)
                if i == 0 == j:
                    ax.plot(offAx+offset-.1,np.linspace(0,-.15*max(density),10),offAx-.2,c=(0,0,0))
                    # ax.text(x=offset-0.2 ,y= -.075*max(density), z=-.3,s=f'{round(0.5*max(density),2)} density' )
                # sns.kdeplot(distances[i]+offset,ax=ax,color=colors[i])
            
                
            # ax.plot(xs=offAx+spacing[i], ys=xLine,zs=offAx, c=(0,0,0))
            # ax.plot(xs=offAx+spacing[i], ys=offAx, zs=xLine, c=(0,0,0))
            ax.scatter(xs=xyz[:,0]+offset,ys=xyz[:,1],zs=xyz[:,2],c=cmap,alpha=0.7)
        ax.set_title(f'{round(0.5*max(density),2)} density scale bar' )
        ax.set_ylim([-thresh,thresh*15])  
        ax.set_zlim([-thresh,thresh*15])  
        ax.set_xlim([-thresh,thresh*15])  
        clusterRes = [[j['num'],j['score']] for j in clusters]
        clusterRes = pd.DataFrame(clusterRes,columns=['num','silhouette score'])
        saveDir = self._validateDir('clustering_validation')
        clusterRes.to_csv(saveDir/f'{effectLabel}_{tag}_clustering_scores.csv')
        if close:
            plt.close(fig)
        return clusterRes

    def cluster_permutation(self,metric,effectLabel,single_scores: pd.DataFrame,dataSubset:list=[],num_perm:int = 1000,save: bool=False):
        data = self.reshapeEffect(metric)
        label = f'{self.subject}_{effectLabel}'
        if len(dataSubset) > 0:
            # print('parsing via keys')
            data = parseDictViaKeys(data=data,keys=dataSubset)
            tag = 'significant'
        else:
            tag = 'all'
        num_clusters = []
        score_vals =single_scores['silhouette score'].to_list()
        score_num =single_scores['num'].to_list()
        
        # for i in range(5):
        #     loc = np.argmax(score_vals)
        #     cluster_num = score_idx.pop(loc)
        #     score_vals.pop(loc)
        num_clusters = sorted([score_num[i] for i in np.argsort(score_vals)[-5:]],reverse=True)
        clusters = {}
        for j in num_clusters:
            temp = np.zeros([num_perm,1])
            for p in range(num_perm):
                classifier,xyz = self.kmeans_cluster(data,j,True,seed=p)
                labels=classifier.fit_predict(xyz)
                temp[p] = metrics.silhouette_score(xyz,labels)
            clusters[j] = temp
        avgs = [[i,np.mean(j),np.std(j)] for i,j in clusters.items()]
        avgs = pd.DataFrame(avgs,columns=['cluster_num','avg','std'])
                # silhouette_score_samples = metrics.silhouette_samples(xyz,labels)
                # clusters.append({'num':j,'score':silhouette_score,'score_samples':silhouette_score_samples,'clf':classifier})
            # print(i)
        if save:
            avgs.to_csv(self._validateDir('clustering_validation') / f'{effectLabel}_{tag}_cluster_permutation.csv')
        return avgs
        
    
    
    def runEffectClusters(self, effectDict, channel_description,dataSubset:list=[],title='',for_subplot:bool=False, ax: bool or plt.axes=False,  # type: ignore
                          clusterFlag:bool= True, num_clusters=5,save:bool=False,effectLabel:str=''):
        """plot effect sizes for the 3 movements as 3D scatter plot. 
            x-axis is hand
            y-axis is foot
            z-axis is tongue
            ---------
            Parameters
            ---------
            effectDict: dictionary
                output dictionary of one variable from taskPowerCorrelation_analysis
            thresh: float
                minimum value of effect size required for each condition to be flagged as an intereffector
                not this value is a manual test and not an effective substitute for clustering
            dataSubset: list
                list of keys to parse the effectDict dictionary by. keys in this list are included in the visualization, keys not in the list are excluded.
            title: str
                title string of the axes created by this function.
            for_subplot: bool
                wheter or not this function is being displayed in a different subplot.
            ax : bool or plt.axes
                axes passed if for_subplot==True, else false
            cluster: bool
                flag to perform knn clustering on the data    
            """
        data = self.reshapeEffect(effectDict)
        if len(dataSubset) > 0:
            # print('parsing via keys')
            data = parseDictViaKeys(data=data,keys=dataSubset)
            tag = '_sig'
        else:
            tag=''
        n_samp = len(data)
        print(f'{title} num_chans:{n_samp}')
        xyz = np.empty([n_samp,3])
        if not for_subplot:
            fig = plt.figure(f'{title} effect projection')
            ax = fig.add_subplot(projection='3d')
        chan = ''
        c = (0,0,1)
        cflag = False
        legend = []
        targetClusterMetrics = [] 
        if clusterFlag:
            cluster_res = self.kmeans_cluster(data,num_clusters)
            cluster_labs = cluster_res.labels_
            SCAN_cluster_ID = []
            cluster_dist = np.zeros(cluster_res.n_clusters)
            cluster_angle_difference = np.zeros([cluster_res.n_clusters,2])
            for i,dist in enumerate(cluster_res.cluster_centers_):
                cluster_dist[i] = geometric_mean(dist)
                cluster_angle_difference[i] = angle_distances_3D(angle_3D(dist),[45,45])
            # max_res = [geometric_mean(i) for i in cluster_res.cluster_centers_ if min(i) > thresh] # need this step to remove clusters which center about a decrease in power 
            SCAN_cluster = self._sort_clusters(cluster_dist,cluster_angle_difference)
            # SCAN_cluster = np.where(cluster_dist==max(max_res))
            SCAN_euclid = cluster_dist[SCAN_cluster]
            print(f'\n\n{title} results\nSCAN Cluster is {SCAN_cluster},\ncoordinates: {cluster_res.cluster_centers_[SCAN_cluster]}\n distance: {SCAN_euclid}')
            cmap = [self.colorPalletBest[i] for i in range(len(np.unique(cluster_labs)))]
            
        for i,(k,v) in enumerate(data.items()):
            # locs = v.keys()
            h = v['Hand'] # x -> hand   
            f = v['Foot'] # y -> foot
            t = v['Tongue'] # z -> tongue
            xyz[i] = np.array([h,f,t])
            distance = geometric_mean(xyz[i])
            angles = angle_3D(xyz[i])
            if chan != k[0:2]:
                chan = k[0:2]
                if cflag:
                    c = (i/n_samp,0,1)
                    cflag = False
                else:
                    c = (.4,i/n_samp,0)
                    cflag = True
                
                legend.append(chan)
                lab = chan
            else:
                lab = '_'
            if clusterFlag:
                c_lab = cluster_labs[i]
                c = cmap[c_lab]
                if c_lab == SCAN_cluster:
                    SCAN_cluster_ID.append(1)
                    print(f'{k}: {distance} dist\nhand {round(h,2)} foot {round(f,2)} tongue {round(t,2)}')
                    targetClusterMetrics.append([k,i,distance,angles[0],angles[1],xyz[i]])
                    print(f'cluster {c_lab}')
                    size = 50
                else:
                    SCAN_cluster_ID.append(0)
                    size = 10
            else: 
                size = 10
            
            ax.scatter(xs=h,ys=f,zs=t,s = size,color=c,label=lab)
        threshDict = {k[0]:k[1:] for k in targetClusterMetrics}
        if clusterFlag and save:
            
            channel_labels = {i:[j,channel_descriptions[i],k] for i,j,k in zip(data.keys(),cluster_labs,SCAN_cluster_ID)}
            filename = f'{self.subject}_{self.sessionID}_{title}_{effectLabel}_{num_clusters}{tag}_SCANcluster.mat'
            savedir = self._validateDir('clustering_result')
            output = {'clusterRes':threshDict}
            scio.savemat(savedir/filename,mdict=output,format='5')
            filename = f'{self.subject}_{self.sessionID}_{title}_{effectLabel}_{num_clusters}{tag}_clustered_channel_labels.mat'
            scio.savemat(savedir/filename,mdict=channel_labels,format='5')
            
        # ax.scatter(xs=xyz[:,0],ys=xyz[:,1],zs=xyz[:,2])
        axLine = np.linspace(-np.max(abs(xyz.flatten()),axis=-1)*2,np.max(abs(xyz.flatten()),axis=-1)*2,10)
        offAx = np.linspace(0,0,10)
        ax.plot(xs=axLine,ys=offAx, zs=offAx, c=(0,0,0))
        ax.plot(xs=offAx, ys=axLine,zs=offAx, c=(0,0,0))
        ax.plot(xs=offAx, ys=offAx, zs=axLine, c=(0,0,0))
        ax.set_xlabel(f'hand {effectLabel}')
        ax.set_ylabel(f'foot {effectLabel}')
        ax.set_zlabel(f'tongue {effectLabel}')
        ax.set_title(f'{self.subject}\n{title} data cluster')
        # ax.set_xlim(0,1)
        # ax.set_ylim(0,1)
        # ax.set_zlim(0,1)
        # ax.legend()
        ax.grid(False)
        # plt.grid(visible=False)
        # sns.despine()
        
        # distinctipy.color_swatch(cmap)
        print(cluster_dist)
        print(cluster_angle_difference)
        return ax,threshDict
    
    def _sort_clusters(self,distances, angle_differences):
        max_dist = np.argmax(distances)
        angle_h = [i[0] for i in angle_differences]
        angle_v = [i[1] for i in angle_differences]
        horiz = np.argmin(angle_h)
        vert = np.argmin(angle_v)
        if horiz == vert == max_dist:
            return max_dist
        elif horiz==vert or vert==max_dist or horiz == max_dist:
            if horiz==vert and distances[horiz] >= 0.35*distances[max_dist]:
                return horiz
            elif distances[horiz] >= 0.5*distances[max_dist]:
                return horiz
            elif distances[vert] >= 0.5*distances[max_dist]:
                return vert
            else:
                dist = np.delete(distances,horiz)
                h = np.delete(angle_h,max_dist)
                v = np.delete(angle_v,max_dist)
                ang = [[i,j] for i,j in zip(h,v)]
                return self._sort_clusters(dist,ang)
        
        else:
            dist = np.delete(distances,max_dist)
            h = np.delete(angle_h,max_dist)
            v = np.delete(angle_v,max_dist)
            ang = [[i,j] for i,j in zip(h,v)]
            return self._sort_clusters(dist,ang)
        
    
    def kmeans_cluster(self,data:dict,num_clusters:int,forOptimization: bool=False,seed:int=0):
        channels = data.keys()
        n_samp = len(data)
        xyz = np.empty([n_samp,3])
        for i,(k,v) in enumerate(data.items()):
            # locs = v.keys()
            h = v['Hand'] # x -> hand
            f = v['Foot'] # y -> foot
            t = v['Tongue'] # z -> tongue
            xyz[i] = np.array([h,f,t])


        cluster = KMeans(n_clusters=num_clusters,random_state=seed, n_init='auto')
        cluster.fit(xyz)
        labels = cluster.labels_
        cluters_accessed = len(np.unique(labels))        
        if forOptimization:
            return cluster, xyz
        return cluster


    def plotAllEffects(self,threshholds:list,):
        """
        ----------
        Parameters
        ----------
            effectSizeDict: list(dict)
                list of dictionaries containing the different effects for each channel and each test run. 
            threshholds: list
                list of minimum values of effect size required, paired to effect size types, for each condition to be flagged as an intereffector.
                index of this must be equal to index of effectSizeDict passed
                not this value is a manual test and not an effective substitute for clustering
            dataSubset: list
                list of keys to parse the effectDict dictionary by. keys in this list are included in the visualization, keys not in the list are excluded.
            title: str
                title string of the axes created by this function."""
        pass
        
    def reshapeEffect(self,effect):
        out = {}
        for k,v in effect.items():
            for c, r in v.items():
                temp = {k.split('_')[-1]:r}
                if c in out.keys():
                    out[c].update(temp)
                else:
                    out[c] = temp
        return out
    def parse_results_for_triple_responders(self,result:dict,dataSubset:list=[],comparison:str='greater',save:bool=False, label = 'all',thresh=0.15):
        result = self.reshapeEffect(result)
        if len(dataSubset) > 0:
            # print('parsing via keys')
            result = parseDictViaKeys(data=result,keys=dataSubset)

        allChans = list(result.keys())
        allData = np.array([[h['Hand'],h['Foot'],h['Tongue']] for h in result.values()])
        testDict = {i:j for i,j in zip(allChans,allData)}
        if comparison == 'less':
            binary_mask = (allData<thresh).astype(int)
        else:
            binary_mask = (allData>thresh).astype(int)
        classes = binary_mask.dot(2 ** np.arange(binary_mask.shape[1]))
        labels={
            0:'na',
            1:'hand',
            2:'foot',
            3:'hand-foot',
            4:'face',
            5:'hand-face',
            6:'foot-face',
            7:'inter'
        }
        non_specific= ['inter','foot-face','hand-face','hand-foot']
        classification = {i:labels[j] for i,j in zip(allChans,classes)}
        # classification = {i:[labels[j],(testDict[i]>thresh).astype(int)] for i,j in zip(allChans,classes)}
        inter = [i for i,j in classification.items() if j=='inter']
        multiMotor = [i for i,j in classification.items() if j in non_specific]
        return inter,classification, multiMotor

    


def epoch_powerAverage(a,f_slice = []):
    averagePower = np.empty(len(a))
    for i,epoch in enumerate(a):
        if len(f_slice)>1:
            # print('slicing')
            averagePower[i]=np.mean(sliceArray(epoch,f_slice))
        else: 
            averagePower[i]=np.mean(epoch)
    return averagePower
def parseDictViaKeys(data,keys):
    res = {k:data[k] for k in keys}
    return res

def single_channel_pwelch(array:np.ndarray,fs:int,window:np.ndarray,overlap=0.5,test=False,f_bound:list = [1,301]) -> np.ndarray:
    """
    function to pass to a dataframe as a lambda function to perform columnwise PSDs on epoched data 
    """
    Nx_orig = len(window)
    Nx = len(window)
    resample_fs_flag = False
    while len(window) > len(array):
        resample_fs_flag = True
        window = sig.get_window('hann',Nx=int(len(window)/2))
        Nx = len(window)
        print(f'reduced window to {Nx} samples')


    f,pxx = sig.welch(x=array,fs=fs,window=window,noverlap=int(len(window)*overlap),scaling='density')
    if test:
        fig,ax = method_plot(pxx,f,logy=True)
        ax.axvline(f[301])
        plt.show()
    if resample_fs_flag:
        resamp_ratio = Nx_orig / Nx
        resampled_length = int((len(f) - 1) * resamp_ratio) + 1
        resampled_f = np.arange(resampled_length, dtype=float)
        pxx = np.interp(resampled_f, f, pxx)
        f = resampled_f

    on = np.where(f==f_bound[0])[0][0]
    off = np.where(f==f_bound[-1])[0][0]
    f,pxx = f[on:off],pxx[on:off]
    return pxx

def method_plot(y,x = False, log = False, logx = False,logy=False):
    fig = plt.figure()
    ax = plt.subplot(1,1,1)
    if type(x) == bool:
        x = np.linspace(0,1,len(y))
        xlab = 'au'
    else:
        xlab = 'actual scale'
    if logx:
        ax.semilogx(x,y)
        ax.set_xlabel(xlab)
    elif logy:
        ax.semilogy(x,y)
        ax.set_xlabel(xlab)
    elif log:
        ax.loglog(x,y)
        ax.set_xlabel(xlab)
    else:
        ax.plot(x,y)
        ax.set_xlabel(xlab)
    return fig, ax

def alphaSortDict(a:dict)->dict:
    sortkeys = sorted(a)
    output = {k:a[k] for k in sortkeys}
    return output

def find_intervals(array):
    # Initialize the list of intervals
    intervals = []
    # Start the current interval with the first element
    start = array[0]

    # Iterate over the array starting from the second element
    for i in range(1, len(array)):
        # If the difference from the previous to the current is not 1, we've found the end of an interval
        if array[i] - array[i - 1] != 1:
            # Add the (start, end) of the interval to the list
            intervals.append((start, array[i - 1]))
            # Start a new interval with the current element
            start = array[i]
    
    # Add the last interval if the array does not end on a jump
    if len(array) > 1 and array[-1] - array[-2] == 1:
        intervals.append((start, array[-1]))

    return intervals

def writePickle(struct,fpath:Path,fname):
    if fname.find('.pkl')<-1:
        fname = f'{fname}.pkl'
    fname = fpath / f'{fname}'
    with open(fname,'wb') as handle:
        pickle.dump(struct,handle)
def readPickle(fpath):
    with open(fpath, 'rb') as handle:
        out = pickle.load(handle)
    return out

def sliceDict(dictionary,keys2Slice):
    return {k:dictionary[k] for k in keys2Slice}

def extractInterval(intervals,b):
    for i in intervals:
        if i[0] ==b: 
            return i
    return None

def sliceArray(array, interval):
    return array[interval[0]:interval[1]]
def adjust_color(color: tuple,intensity:float):
    colour = [intensity*i for i in color]
    return tuple(colour)
def divide_by_array(data,divisor):
    res = np.divide(data,divisor)
    return res

def complex_angle(res):
    angle = np.arctan(np.imag(res)/np.real(res)) *180/np.pi
    if np.real(res) <0: # quadrants 2 and 3
        if np.imag(res)<0: # quad 3
            theta = 180+angle
        else: #quad 2
            theta = 180+angle 
    else: # quadrants 1 and 4
        if np.imag(res)<0: #quad 4
            theta = 360 + angle
        else: #quadrant 1
            theta = angle
    return theta





"""Script for debugging"""

if __name__ == '__main__':
    import platform
    localEnv = platform.system()
    userPath = Path(os.path.expanduser('~'))
    if localEnv == 'Windows':
        dataPath = userPath / r"Box\Brunner Lab\DATA\SCAN_Mayo"
    else:
        dataPath = userPath/"Library/CloudStorage/Box-Box/Brunner Lab/DATA/SCAN_Mayo"
    SUBJECT = 'SLCH020'
    # sessions = ['pre_ablation']
    # sessions = ['post_ablation']
    # sessions = ['pre_ablation','post_ablation']
    GAMMA_RANGE = [70,170]
    # for session in sessions:
    SESSION = 'aggregate'
    if True:
        a = SCAN_SingleSessionAnalysis(dataPath,SUBJECT,SESSION,remove_trajectories=[],
                load=True,plot_stimuli=False,gammaRange=GAMMA_RANGE,refType='common')
        fig = plt.figure(figsize=(20,8))
        row = 1; col =1
        r_sq, p_vals, U_res, d_res,roc_res = a.task_power_analysis(save=True)
        sig_chans, nonsig_chans, channel_descriptions = a.returnSignificantLocations(p_vals,alpha=0.05)
        # x = a.cluster_optimization(r_sq,'r_sq',dataSubset=[],close=False,save=True)
        metric = r_sq
        EFFECT_LABEL = 'r_sq'
        datasubset = sig_chans
        datasubset = []
        ax2 = fig.add_subplot(row, col, 1, projection='3d')
        ax2.view_init(elev=30, azim=105, roll=0)
        a.runEffectClusters(r_sq,
            channel_description=channel_descriptions,title=EFFECT_LABEL,
            dataSubset=datasubset, num_clusters=5,ax=ax2,for_subplot=True,
            effectLabel='(r^2)',save=False)
        # a.extractAllERPs(plot=True,show=False,save=True,close=True,gamma=True,beta=False,mu=False)
        # a.run_coactivation(save=True,plot=False)
        # a.show()
        # a.probeSignalQuality('OR_7_8')
        # a.export_session_EMG()
        # a.export_epochs(signalType='EMG',fname='emg')
        
        # precentral_locations = ['HL7', 'HL8', 'HL9', 'IL13', 'IL14', 'JL12', 'JL13', 'JL14', 'KL7', 'KL8', 'KL9', 'KL10', 'KL11', 'KL12', 'KL13', 'KL14', 'KL15', 'KL16', 'LL4', 'LL5', 'LL6', 'LL7', 'LL8', 'LL9', 'LL10', 'ML3', 'ML4', 'ML5', 'ML8', 'ML9', 'NL11', 'NL12']
        # precentral_locations = [i[:2]+'_'+i[2:] for i in precentral_locations]
        
        fig2_brains = True
        if fig2_brains:
            
            # a.parse_results_for_triple_responders(effect_of_interest,precentral_locations,save=True,label='precentral')
            a.parse_results_for_triple_responders(metric,sig_chans,save=True,label='significant',thresh=0.1)
            a.parse_results_for_triple_responders(metric,save=True,label='all',thresh=0.1)
            
            # cluster_res = a.cluster_optimization(effect_of_interest,effect_name,dataSubset=datasubset,close=False,save=True)
            # a.cluster_permutation(effect_of_interest,effect_name,dataSubset=datasubset, single_scores=cluster_res,save=True)
            # a.show()
            
            # sig_r,sig_d,sig_roc,sig_U = a.aggregateResults(r_sq, p_vals, U_res, d_res,roc_res,saveMAT=False)
            
        
            # a.visualizeMetrics(r_sq, d_res,roc_res,U_res,numBins=40) # all channels
        # a.show()
