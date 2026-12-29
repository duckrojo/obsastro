import astropy.time as apt

file = 'data/chiron_202512'

priority_out = 2
plan = 1112
repeats = 16

filename = f"out/{apt.Time.now().strftime('%Y%m%d')}.{priority_out:d}.ROJO-25B-6004.txt"
print(f"Writing priority {priority_out} for plan #{plan} to {filename}")

with open(filename, "w") as fp:
    fp.write("""#Plan_ID|OBJECT|Coord (J2000)           |Vmag |Decker|Iodine|ThAr|Lamp_order|MaxSNR|#ofExp|ExpTime|date_start|date_end  |utdate_start       |utdate_end         |Comments
#0      |1     |2                       |3    |4     |5     |6   |7         |8     |9     |10     |11        |12        |13                 |14                 |15
""")

    for line in open(file).readlines():

        hd, number, ra, dec, vmag, priority, exptime = line.split()
        if int(priority) != priority_out:
            continue
        ra = float(ra)/15
        dec = float(dec)

        hra,rmd = int(ra), ra%1
        mra, rmd = int(rmd*60), (rmd*60)%1
        sra = rmd*60
        hdc,rmd = int(dec), abs(dec)%1
        mdc, rmd = int(rmd*60), (rmd*60)%1
        sdc = rmd*60
        for copy_id in range(repeats):
            fp.write(f'{plan}    |HD{number}|{hra:02d} {mra:02d} {sra:05.2f} {hdc:+03d} {mdc:02d} {sdc:05.2f}|{float(vmag):.3f}|    2 |    N |  Y |       -1 |  200 |    1 |'
                     f' {int(float(exptime)*60):5d} |          |          |                   |                   | Please observe daily through December\n')

