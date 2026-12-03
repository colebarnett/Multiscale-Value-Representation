# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 14:38:45 2026

@author: coleb
"""

class SessionData:
    """Holds loaded data for all sessions. Build once in Whitehall_Main, pass everywhere."""

    def __init__(self, sessions, spikes_list, behav_list, lfp_list):
        assert len(sessions) == len(spikes_list) == len(behav_list) == len(lfp_list)
        self.sessions = list(sessions)
        self.spikes_list = spikes_list
        self.behav_list = behav_list
        self.lfp_list = lfp_list

    def get(self, s: int, session: str):
        # s: index of the session; session: its name, e.g. "braz20260728_03_te2536"
        assert self.sessions[s] == session
        return self.spikes_list[s], self.behav_list[s], self.lfp_list[s]

    def items(self):
        # yields (s, session, Spikes, Behav, LFP) for every session
        for s, session in enumerate(self.sessions):
            yield s, session, self.spikes_list[s], self.behav_list[s], self.lfp_list[s]

    def __len__(self):
        return len(self.sessions)