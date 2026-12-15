package minicpbp.examples;

import minicpbp.engine.core.IntVar;
import minicpbp.engine.core.Solver;
import static minicpbp.cp.Factory.*;
import py4j.GatewayServer;
import java.util.Map;
import java.util.stream.IntStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.IntBuffer;

/**
 * Py4J server that computes Nonogram semantic loss + per-(cell,value) gradients
 * for a batch of (clues, marginals) instances.
 */
public class NonogramLossServer {

    private final int boardDim;
    private final int maxNumPerHint;
    private final int cellsPerInstance;
    private final int cluesPerInstance;
    private final int marginalsPerInstance;
    private final int resultsPerInstance;

    public NonogramLossServer(int boardDim, int maxNumPerHint) {
        this.boardDim = boardDim;
        this.maxNumPerHint = maxNumPerHint;
        this.cellsPerInstance = boardDim * boardDim;
        this.cluesPerInstance = 2 * boardDim * maxNumPerHint;
        this.marginalsPerInstance = cellsPerInstance * 2;
        this.resultsPerInstance = 1 + cellsPerInstance * 2;
    }

    /**
     * Build a new Solver for one instance: boardDim² binary IntVars + 2·boardDim Regular constraints.
     * DFAs come from the global NonogramDFA cache, so per-clue construction is amortized.
     *
     * @param cluesFlat int[] of length 2*boardDim*maxNumPerHint, top clues then left clues.
     */
    private Object[] buildSolver(int[] cluesFlat) {
        Solver cp = makeSolver();
        IntVar[] cells = makeIntVarArray(cp, cellsPerInstance, 2); // domain {0,1}
        for (int i = 0; i < cellsPerInstance; i++) cells[i].setName("c" + i);

        int[] clue = new int[maxNumPerHint];

        // Top clues: clue[c] constrains cells in column c (cells of indices c, c+boardDim, c+2*boardDim, ...).
        for (int c = 0; c < boardDim; c++) {
            System.arraycopy(cluesFlat, c * maxNumPerHint, clue, 0, maxNumPerHint);
            NonogramDFA.Dfa dfa = NonogramDFA.forClue(clue);
            IntVar[] col = new IntVar[boardDim];
            for (int r = 0; r < boardDim; r++) col[r] = cells[r * boardDim + c];
            cp.post(regular(col, dfa.transitionFct, dfa.initialState, dfa.finalStates));
        }

        // Left clues: clue[r] constrains cells in row r.
        int leftOffset = boardDim * maxNumPerHint;
        for (int r = 0; r < boardDim; r++) {
            System.arraycopy(cluesFlat, leftOffset + r * maxNumPerHint, clue, 0, maxNumPerHint);
            NonogramDFA.Dfa dfa = NonogramDFA.forClue(clue);
            IntVar[] row = new IntVar[boardDim];
            for (int c = 0; c < boardDim; c++) row[c] = cells[r * boardDim + c];
            cp.post(regular(row, dfa.transitionFct, dfa.initialState, dfa.finalStates));
        }

        return new Object[]{cp, cells};
    }

    /**
     * Input: B x 2*boardDim*maxNumPerHint clues as little-endian ints and B x boardDim^2 x 2 marginals
     * as little-endian doubles. Output: for each instance, the loss followed by 2 gradients per cell.
     * A solver is built for every instance, since the constraints depend on its clues.
     */
    public byte[] computeBatch(byte[] flatCluesBytes, byte[] flatMarginalsBytes) {
        IntBuffer cluesBuf = ByteBuffer.wrap(flatCluesBytes).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
        DoubleBuffer margBuf = ByteBuffer.wrap(flatMarginalsBytes).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();

        int batchSize = margBuf.capacity() / marginalsPerInstance;
        if (batchSize == 0 || cluesBuf.capacity() != batchSize * cluesPerInstance) {
            throw new IllegalArgumentException(
                    "Size mismatch: marginals capacity=" + margBuf.capacity()
                    + " (expected " + batchSize * marginalsPerInstance + ")"
                    + ", clues capacity=" + cluesBuf.capacity()
                    + " (expected " + batchSize * cluesPerInstance + ")");
        }

        double[] allResults = new double[batchSize * resultsPerInstance];

        int[] allClues = new int[batchSize * cluesPerInstance];
        cluesBuf.get(allClues);

        double[] allMargs = new double[batchSize * marginalsPerInstance];
        margBuf.get(allMargs);

        IntStream.range(0, batchSize).parallel().forEach(b -> {
            int[] clues = new int[cluesPerInstance];
            System.arraycopy(allClues, b * cluesPerInstance, clues, 0, cluesPerInstance);

            Object[] built = buildSolver(clues);
            Solver cp = (Solver) built[0];
            IntVar[] cells = (IntVar[]) built[1];

            int margOff = b * marginalsPerInstance;
            for (int i = 0; i < cellsPerInstance; i++) {
                cells[i].resetMarginals();
                cells[i].setMarginal(0, allMargs[margOff + i * 2]);
                cells[i].setMarginal(1, allMargs[margOff + i * 2 + 1]);
            }

            int resOff = b * resultsPerInstance;
            allResults[resOff] = cp.globalLossFct();

            Map<IntVar, double[]> gradMap = cp.globalGradients();
            int[] domainScratch = new int[2];
            for (int i = 0; i < cellsPerInstance; i++) {
                double[] g = gradMap.get(cells[i]);
                if (g == null) continue;
                // Regular may already have removed a value from the cell's domain, so gradient slot j
                // belongs to the j-th value still in the domain, not to value j.
                int s = cells[i].fillArray(domainScratch);
                for (int j = 0; j < s; j++) {
                    int val = domainScratch[j]; // 0 or 1
                    allResults[resOff + 1 + i * 2 + val] = g[j];
                }
            }
        });

        ByteBuffer outBb = ByteBuffer.allocate(allResults.length * 8).order(ByteOrder.LITTLE_ENDIAN);
        outBb.asDoubleBuffer().put(allResults);
        return outBb.array();
    }

    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("Usage: NonogramLossServer <port> <boardDim> [maxNumPerHint]");
            System.err.println("  defaults: boardDim=7 → maxNumPerHint=4; boardDim=15 → maxNumPerHint=5");
            System.exit(1);
        }
        int port = Integer.parseInt(args[0]);
        int boardDim = Integer.parseInt(args[1]);
        int maxNumPerHint;
        if (args.length >= 3) {
            maxNumPerHint = Integer.parseInt(args[2]);
        } else if (boardDim == 7) {
            maxNumPerHint = 4;
        } else if (boardDim == 15) {
            maxNumPerHint = 5;
        } else {
            System.err.println("Need explicit maxNumPerHint for boardDim=" + boardDim);
            System.exit(1);
            return;
        }
        new GatewayServer(new NonogramLossServer(boardDim, maxNumPerHint), port).start();
        System.out.println("Nonogram Loss Server Started (port " + port
                + ", boardDim=" + boardDim + ", maxNumPerHint=" + maxNumPerHint + ").");
    }
}
