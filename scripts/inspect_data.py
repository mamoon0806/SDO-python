"""Milestone 1: load the example demo data and print a structural summary.

Compare the output with the MATLAB commands printed at the bottom.
Usage:  uv run python scripts/inspect_data.py
"""

import numpy as np

from sdo.io import DEMO_PP, DEMO_XT, load_pp_data, load_xt_data

XT_CH_NO = 6  # MATLAB 1-based, as in sdoAnalysis_demo.m (Example IN x EMG)
PP_CH_NO = 4


def main() -> None:
    xt = load_xt_data(DEMO_XT)
    pp = load_pp_data(DEMO_PP)

    print("=== xtData ===")
    print(f"nTrials = {xt.n_trials}, nChannels = {xt.n_channels}, fs = {xt.fs:g} Hz")
    print("sensors:", xt.sensor)
    print("trTimeLen (s):", xt.tr_time_len)
    lens = np.array([[len(c.envelope) for c in chans] for chans in xt.trials]).T
    print("envelope length per [ch x tr] (unique per trial):",
          [sorted(set(lens[:, tr])) for tr in range(xt.n_trials)])
    fs_all = {c.fs for chans in xt.trials for c in chans}
    print("fs values across all channels/trials:", fs_all)
    mx, mn = xt.channel_range()
    print("channelAmpMax [ch x tr]:\n", np.array2string(mx, precision=4))
    print("channelAmpMin [ch x tr]:\n", np.array2string(mn, precision=6))

    print("\n=== ppData ===")
    print(f"nTrials = {pp.n_trials}, nChannels = {pp.n_channels}, fs = {pp.fs:g} Hz")
    print("sensors:", pp.sensor)
    print("trTimeLen (s):", pp.tr_time_len)
    print("nTrialEvents [unit x tr]:\n", pp.n_trial_events)
    # consistency: nEvents vs length(times)
    bad = [(tr, u) for tr, units in enumerate(pp.trials) for u, un in enumerate(units)
           if un.n_events != un.times.size]
    print("nEvents != length(times) at (tr,u):", bad or "none")

    print("\n=== demo pair ===")
    print(f"XT_CH_NO={XT_CH_NO} -> '{xt.sensor[XT_CH_NO - 1]}'")
    print(f"PP_CH_NO={PP_CH_NO} -> '{pp.sensor[PP_CH_NO - 1]}'")
    print("spikes of demo unit per trial:", pp.n_trial_events[PP_CH_NO - 1])
    print("total:", pp.n_trial_events[PP_CH_NO - 1].sum())

    print("\n--- MATLAB equivalents for cross-checking ---")
    print("size(xtData), {xtData{1,1}.sensor}, xtData{1,1}(1).fs")
    print("[xtdc.channelAmpMax], [ppdc.nTrialEvents], ppdc.trTimeLen, xtdc.trTimeLen")


if __name__ == "__main__":
    main()
