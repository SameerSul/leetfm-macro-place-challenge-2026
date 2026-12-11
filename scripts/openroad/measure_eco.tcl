# Source after reading one post-CTS, pre-global-route ODB, Liberty and SDC.
# Configure both arms' routing layers, track grids and wire RC identically.
namespace eval eco {}

proc eco::macro_manifest {} {
    set block [ord::get_db_block]
    set die [$block getDieArea]
    set grid [[[ord::get_db] getTech] getManufacturingGrid]
    if {$grid <= 0} { error "Missing manufacturing grid" }
    set clocks {}
    foreach clock [all_clocks] { lappend clocks [get_full_name $clock] }
    if {![llength $clocks]} { error "No constrained clocks" }
    set geometry [list [list grid $grid [$block getDbUnitsPerMicron]] \
        [list die [$die xMin] [$die yMin] [$die xMax] [$die yMax]] \
        [list clocks [lsort $clocks]]]
    set macros {}
    foreach inst [$block getInsts] {
        set master [$inst getMaster]
        if {![string match BLOCK* [$master getType]]} { continue }
        set box [$inst getBBox]
        set bounds [list [$box xMin] [$box yMin] [$box xMax] [$box yMax]]
        if {![$inst isFixed]} { error "Movable SRAM [$inst getName]" }
        foreach x $bounds {
            if {$x % $grid != 0} { error "Off-grid SRAM [$inst getName]" }
        }
        lappend macros [list [$inst getName] [$master getName] [$inst getOrient] \
                            [$inst getPlacementStatus] {*}$bounds]
    }
    if {![llength $macros]} { error "No hard macros to verify" }
    return [concat $geometry [lsort -index 0 $macros]]
}

proc eco::measure {dir} {
    if {[file exists $dir]} { error "Measurement directory already exists: $dir" }
    file mkdir $dir
    check_placement
    set_propagated_clock [all_clocks]
    set original [eco::macro_manifest]
    estimate_parasitics -placement
    global_route -congestion_iterations 30 -allow_congestion -congestion_report_file $dir/congestion.rpt
    estimate_parasitics -global_routing
    check_placement
    if {$original ne [eco::macro_manifest]} { error "Hard geometry changed during routing" }
    set fp [open $dir/macros.tcllist w]
    foreach record $original { puts $fp $record }
    close $fp
    report_design_area
    report_wire_length -global_route -summary
    set data {}
    foreach delay {max min} {
        if {![llength [find_timing_paths -path_delay $delay -group_path_count 1]]} {
            error "No constrained $delay timing paths"
        }
        set w [sta::format_time [sta::worst_slack_cmd $delay] 8]
        set t [sta::format_time [sta::total_negative_slack_cmd $delay] 8]
        lappend data [list $delay $w $t]
        report_checks -path_delay $delay -group_path_count 1 -sort_by_slack -digits 12 -format json > $dir/$delay-groups.json
    }
    set fp [open $dir/slack.tsv.tmp w]
    foreach record $data { puts $fp [join $record "\t"] }
    close $fp
    file rename $dir/slack.tsv.tmp $dir/slack.tsv
}
