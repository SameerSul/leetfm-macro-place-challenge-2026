# Each invocation starts a fresh OpenROAD process with the same design setup.
set here [file dirname [info script]]
read_db $::env(TIMING_INPUT)
source $::env(TIMING_DESIGN_TCL)
source [file join $here measure_eco.tcl]
set output $::env(TIMING_OUTPUT)
if {$::env(TIMING_ARM) eq "measure"} {
    eco::measure $output
    if {$::env(TIMING_RANK)} {
        report_checks -path_delay max -slack_max 0 -group_path_count 128 \
            -sort_by_slack -format json > $output/paths.json
        set fp [open $output/masters.txt w]
        foreach lib [[ord::get_db] getLibs] {
            foreach master [$lib getMasters] { puts $fp [$master getName] }
        }
        close $fp
    }
    exit
}

proc pin_map {inst} {
    set pairs {}
    foreach pin [$inst getITerms] {
        set net [$pin getNet]
        set net_id disconnected
        if {$net ne "NULL"} { set net_id [$net getId] }
        set term [$pin getMTerm]
        lappend pairs [list [$term getName] [$term getIoType] [$term getSigType] $net_id]
    }
    return [lsort -index 0 $pairs]
}

set baseline [eco::macro_manifest]
if {$::env(TIMING_ARM) eq "resize"} {
    set fp [open $::env(TIMING_CHANGES)]
    while {[gets $fp line] >= 0} {
        lassign [split $line "\t"] name old new
        set inst [[ord::get_db_block] findInst $name]
        if {$inst eq "NULL" || [[$inst getMaster] getName] ne $old} {error "Unknown cell $name"}
        if {[$inst isFixed]} {continue}
        set from [get_lib_cells */$old]
        set to [get_lib_cells */$new]
        if {[llength $from] != 1 || [llength $to] != 1 ||
            ![sta::equiv_cells [lindex $from 0] [lindex $to 0]]} {
            error "Liberty cells $old and $new must be equivalent and unambiguous"
        }
        set pins [pin_map $inst]
        set master [[ord::get_db] findMaster $new]
        if {$master eq "NULL" || ![$inst swapMaster $master]} {error "Cannot resize $name"}
        if {$pins ne [pin_map $inst]} {error "Connectivity changed on $name"}
        puts "Resized $name from $old to $new"
    }
    close $fp
}
detailed_placement
check_placement
if {$baseline ne [eco::macro_manifest]} {error "Hard macro geometry changed"}
write_db $output
