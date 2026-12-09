# Read only. Run from any directory.
$ErrorActionPreference = 'Stop'
$p = Join-Path $PSScriptRoot '../CS2243Project'
$curves = Get-Content "$p/report/assets/data/transport_seeds_curves.json" -Raw | ConvertFrom-Json
foreach ($method in 'k0','k3','k5','adaptive') {
    $rates = foreach ($seed in '1','2','3') {
        $series = $curves.methods.$method.seeds.$seed
        $last = @(for ($i=0; $i -lt $series.env_steps.Count; $i++) {
            if ($series.env_steps[$i] -le 9000000) { $series.success[$i] }
        }) | Select-Object -Last 3
        ($last | Measure-Object -Average).Average
    }
    "$method : $rates ; mean $(($rates | Measure-Object -Average).Average)"
}
$wins=0; $losses=0
foreach ($run in 'headroom_paired','headroom_paired_s2','headroom_paired_s3') {
    $d = "$p/results/exp13/$run"
    $rows = Import-Csv "$d/arms.csv"
    "$run : " + (($rows | ForEach-Object { "$($_.arm)=$($_.success) (n=$($_.n_episodes))" }) -join ', ')
    $pair=(Get-Content "$d/paired_tests.json" -Raw | ConvertFrom-Json).i_allk_N32_vs_ii_k0_N640
    $wins+=$pair.x_only; $losses+=$pair.y_only
}
$n=$wins+$losses; $term=[Math]::Pow(0.5,$n); $tail=$term
for ($i=1; $i -le [Math]::Min($wins,$losses); $i++) {
    $term *= ($n-$i+1)/$i
    $tail += $term
}
"Discordances $wins/$losses; conditional exact two-sided p=$(2*$tail)"
foreach ($variant in 'analysis','analysis_keep_diverged') {
    $rows=@(Import-Csv "$p/results/exp14/$variant/rule1_rows.csv" | Where-Object feature -eq cluster_label)
    "$variant cluster labels: $(($rows | Where-Object narrower -eq True).Count)/$($rows.Count); censored=$(($rows | Where-Object censored -eq True).Count)"
}
# The original header has both N (bank size) and n (episode count).
Get-Content "$p/figures/exp28/exp28_transport.csv" | Select-Object -Skip 1 |
    ConvertFrom-Csv -Header task,energy,k,bank,gain,se,episodes |
    Where-Object { $_.energy -eq 'critic b0' -and $_.bank -eq '32' } | Format-Table
