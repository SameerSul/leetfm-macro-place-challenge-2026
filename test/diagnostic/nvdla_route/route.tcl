set ng /source/Enablements/NanGate45
read_db /work/$::env(ARM)-cts.odb
read_liberty $ng/lib/NangateOpenCellLibrary_typical.lib
read_liberty $ng/lib/fakeram45_256x64.lib
read_sdc /source/Flows/NanGate45/nvdla/constraints/NV_NVDLA_partition_c.sdc
set_wire_rc -signal -layer metal3
set_wire_rc -clock -layer metal5
set_propagated_clock [all_clocks]
make_tracks
set_routing_layers -signal metal2-metal10 -clock metal3-metal10
global_route -congestion_iterations 30 -allow_congestion -congestion_report_file /work/$::env(ARM)-congestion.rpt
estimate_parasitics -global_routing
report_worst_slack -max
report_tns
report_design_area
report_wire_length -global_route -summary
exit
